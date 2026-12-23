"""Produce metrics, reward plot, audit, and a report draft only from observed files."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from common import *
from score import score, compare

def pct(x):
    return f"{100*x:.2f}%"

def diagnostics(rows,details,refs):
    byid={r["id"]:r["answer"] for r in refs}
    n=len(rows)
    correct=[r for r in rows if is_correct(r["text"],byid[r["id"]])]
    def short(r):
        return len(r["text"].split("####")[0].split()) < 5
    return dict(multiple_markers=sum(r["text"].count("####")>1 for r in rows),
                short_reasoning=sum(short(r) for r in rows),
                correct_but_short=sum(short(r) for r in correct),
                correct_count=len(correct), n=n, truncations=sum(r["truncated"] for r in details))

def curve(root,rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    batches=defaultdict(list)
    for r in rows:
        batches[r["rollout"]].append(r)
    raw=[]
    for i,b in sorted(batches.items()):
        groups=defaultdict(list)
        for r in b: groups[r["id"]].append(r["reward"])
        raw.append(dict(step=i,generations=i*8,mean_reward=statistics.mean(r["reward"] for r in b),
            correctness=statistics.mean(r["correct"] for r in b),
            format=statistics.mean(r["format"] for r in b),mean_tokens=statistics.mean(r["tokens"] for r in b),
            zero_variance=statistics.mean(len(set(v))==1 for v in groups.values())))
    with (root/"reward_curve.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=raw[0].keys()); writer.writeheader(); writer.writerows(raw)
    fig,ax=plt.subplots(figsize=(8,4.4))
    x=[r["step"] for r in raw]
    for key,label,color in [("mean_reward","Total reward","#2459a0"),("correctness","Correctness","#368462")]:
        y=[r[key] for r in raw]
        ax.plot(x,y,alpha=.20,color=color,linewidth=.8)
        ax.plot(x,[statistics.mean(y[max(0,i-19):i+1]) for i in range(len(y))],label=label,color=color)
    ax.set(xlabel="Optimizer step (8 new completions)",ylabel="Mean reward",ylim=(-.02,1.12))
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(root/"reward_curve.png",dpi=180); plt.close(fig)
    return raw

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",default="runs/main")
    a=p.parse_args()
    root=Path(a.run)
    refs=read_rows("data/dev.jsonl","id")
    metrics=read_json(root/"dev_metrics.json")
    sel=read_json(root/"selection.json")["best_dpo"]
    pair_stats=read_json(root/"pair_stats.json")
    collection=read_json(root/"collection_stats.json")
    names=("base","dpo","dpo_beta03","grpo")
    predictions={n:read_rows(root/f"dev_answers_{n}.jsonl","id") for n in names}
    details={n:read_rows(root/f"dev_answers_{n}.jsonl.details.jsonl","id") for n in names}
    results={n:score(predictions[n],refs) for n in names}
    for n,r in results.items():
        if any(r[k] for k in ("missing","duplicates","extra_ids","field_mismatch")):
            raise RuntimeError(f"Invalid prediction file: {n}")
    tests={n:compare(results[n],results["base"]) for n in names if n!="base"}
    tests["grpo_vs_selected_dpo"]=compare(results["grpo"],results[sel])
    write_json(root/"mcnemar.json",tests)
    d={n:diagnostics(predictions[n],details[n],refs) for n in names}
    write_json(root/"diagnostics.json",d)
    rollouts=read_rows(root/"grpo/rollouts.jsonl")
    if len(rollouts)!=pair_stats["generations"]:
        raise RuntimeError("Unequal generation budgets")
    raw=curve(root,rollouts)
    exp=[]
    for n in names:
        s=read_json(root/n/"summary.json") if n!="base" else {}
        exp.append(dict(name=n,method=s.get("method","base"),generations=s.get("generations",0),
            train_minutes=s.get("train_minutes",0),dev_accuracy=results[n]["accuracy"],
            mean_answer_tokens=metrics[n]["mean_answer_tokens"],answer_share=metrics[n]["answer_share"],
            strict_format_share=metrics[n]["strict_format_share"],truncation_rate=metrics[n]["truncation_rate"],
            peak_memory_gb=s.get("peak_memory_gb",read_json(root/"dev_answers_base.jsonl.stats.json")["peak_memory_gb"]),beta=s.get("beta",""),
            new_generations=pair_stats["generations"] if n=="dpo" else s.get("new_generations",0),
            collection_minutes=collection["seconds"]/60 if n=="dpo" else 0))
    with (root/"experiments.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=exp[0].keys()); w.writeheader(); w.writerows(exp)
    # Choose real errors across distinct IDs, prioritizing also format errors and truncations.
    candidates=[]
    ids=set()
    refs_by_id={r["id"]:r for r in refs}
    for n in ("grpo",sel,"base"):
        failed=[(r,t) for r,t in zip(predictions[n],details[n]) if not results[n]["correct"][r["id"]] and r["id"] not in ids]
        bad_format=[rt for rt in failed if rt[0]["answer"] is None or rt[1]["truncated"]]
        bad_math=[rt for rt in failed if rt[0]["answer"] is not None and not rt[1]["truncated"]]
        picked=(bad_format[:2]+bad_math[:3])
        picked += [rt for rt in failed if rt not in picked][:max(0,5-len(picked))]
        for r,t in picked:
            ref=refs_by_id[r["id"]]
            candidates.append(dict(model=n,id=r["id"],question=ref["question"],reference=ref["answer"],
                                   text=r["text"],answer=r["answer"],truncated=t["truncated"]))
            ids.add(r["id"])
    write_json(root/"error_candidates.json",candidates)
    suspect=[]
    for n in names:
        for r in predictions[n]:
            if results[n]["correct"][r["id"]] and (len(r["text"].split("####")[0].split())<5 or r["text"].count("####")>1):
                suspect.append(dict(model=n,id=r["id"],question=refs_by_id[r["id"]]["question"],text=r["text"],
                                    reference=refs_by_id[r["id"]]["answer"]))
    write_json(root/"reward_hacking_candidates.json",suspect)
    test_metrics={}
    test_ids=[r["id"] for r in read_rows("data/test_inputs.jsonl","id")]
    for n in ("base","dpo","grpo"):
        path=root/f"test_answers_{n}.jsonl"
        if path.exists():
            rows=read_rows(path,"id")
            if [r["id"] for r in rows]!=test_ids or any(r["answer"]!=extract_answer(r["text"]) for r in rows):
                raise RuntimeError(f"Invalid test predictions {n}")
            test_metrics[n]=dict(n=len(rows),answer_share=sum(r["answer"] is not None for r in rows)/len(rows),
                                 strict_format_share=sum(format_ok(r["text"]) for r in rows)/len(rows))
    write_json(root/"test_format.json",test_metrics)
    reviews=read_json(root/"error_review.json") if (root/"error_review.json").exists() else []
    bykey={(c["model"],c["id"]):c for c in candidates}
    if reviews:
        if len(reviews)<5 or len({r["id"] for r in reviews})!=len(reviews):
            raise RuntimeError("Review at least five distinct real errors")
        if any((r["model"],r["id"]) not in bykey or not r["category"].strip() or not r["analysis"].strip() for r in reviews):
            raise RuntimeError("Invalid manual review")
    lines=["# HW4: DPO и GRPO", "", "## Методика",
        "Qwen3.5-0.8B, LoRA r=16, alpha=32, одинаковый non-thinking промпт и greedy 256 токенов. "
        f"Из train выбрано {pair_stats['tasks']} задач с seed 42. DPO: четыре sampled решения на задачу, T=0.7, top-p=0.95; "
        f"{pair_stats['all_correct']} полностью правильных, {pair_stats['all_wrong']} полностью неправильных, "
        f"{pair_stats['mixed']} смешанных групп; {pair_stats['pairs']} пар. "
        "Chosen и rejected — исходные генерации, проверенные score.py. DPO: одна эпоха, LR 5e-5, beta 0.1/0.3. "
        "GRPO: независимая base, LR 1e-5, KL beta 0.04, четыре решения, reward = correctness + 0.1 × strict_format.",
        f"Бюджет обоих методов: {len(rollouts)} новых решений. Абляция DPO повторяет те же пары, новых генераций нет.",
        "", "## Dev: результаты", "",
        "| Модель | Accuracy | Число после #### | Строгий формат | Токены | Лимит | Обучение, мин |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in exp:
        lines.append(f"| {r['name']} | {pct(r['dev_accuracy'])} | {pct(r['answer_share'])} | {pct(r['strict_format_share'])} | {r['mean_answer_tokens']:.1f} | {pct(r['truncation_rate'])} | {r['train_minutes']:.1f} |")
    lines += ["",f"По dev выбран {sel}. Разность GRPO − выбранный DPO: {100*(results['grpo']['accuracy']-results[sel]['accuracy']):+.2f} п.п.",
              "", "## Абляция DPO", "",
              f"β=0.3 относительно β=0.1: Δ accuracy {100*(results['dpo_beta03']['accuracy']-results['dpo']['accuracy']):+.2f} п.п.; новых генераций нет."]
    for name in ("dpo","dpo_beta03"):
        history=read_json(root/name/"training_log.json")
        losses=[r["loss"] for r in history if "loss" in r]
        margins=[r["rewards/margins"] for r in history if "rewards/margins" in r]
        if losses: lines.append(f"- {name}: logged loss {losses[0]:.4f} → {losses[-1]:.4f}.")
        if margins: lines.append(f"- {name}: logged preference margin {margins[0]:.4f} → {margins[-1]:.4f}.")
    lines += ["", "## Тест Макнемара", ""]
    for n,t in tests.items():
        lines.append(f"- {n}: Δ={100*t['delta']:+.2f} п.п., только новая модель={t['only_new']}, только сравниваемая={t['only_base']}, p={t['p_value']:.5g}. " +
                     ("Положительный значимый прирост." if t["delta"]>0 and t["p_value"]<.05 else "Положительный значимый прирост не установлен."))
    head=raw[:min(20,len(raw))]; tail=raw[-min(20,len(raw)):]
    lines += ["","## Награда GRPO","","![Reward curve](reward_curve.png)","",
              f"Первые/последние {len(head)} шагов: correctness {statistics.mean(r['correctness'] for r in head):.3f} → {statistics.mean(r['correctness'] for r in tail):.3f}; "
              f"format {statistics.mean(r['format'] for r in head):.3f} → {statistics.mean(r['format'] for r in tail):.3f}; "
              f"доля групп с постоянной наградой {statistics.mean(r['zero_variance'] for r in raw):.3f}. Это описательная статистика rollout, не независимая dev accuracy.",
              "", "## Ошибки и возможный reward hacking",""]
    for n,z in d.items():
        lines.append(f"- {n}: несколько маркеров {z['multiple_markers']}/{z['n']}, менее пяти слов до маркера {z['short_reasoning']}/{z['n']}, "
                     f"среди правильных таких {z['correct_but_short']}/{z['correct_count']}, лимит {z['truncations']}/{z['n']}.")
    lines.append("Короткий ответ — только индикатор, не доказательство взлома награды; проверка рассуждений требует ручного анализа.")
    if reviews:
        for r in reviews:
            c=bykey[r["model"],r["id"]]
            lines.append(f"- {r['model']} / {r['id']}: ответ {c['answer']}, эталон {c['reference']}. {r['category']}: {r['analysis']}")
    else:
        lines.append("**НЕ ЗАВЕРШЕНО:** вручную проверить минимум пять примеров из error_candidates.json и заполнить error_review.json; затем повторно запустить analyze.py.")
    lines += ["","## Ресурсы и ограничения","",
              f"Сбор пар: {collection['seconds']/60:.1f} мин. Пики allocated GPU памяти (GiB): "+
              ", ".join(f"{r['name']}={r['peak_memory_gb']:.2f}" for r in exp if isinstance(r['peak_memory_gb'],(float,int)))+".",
              "Фактические версии и устройство зафиксированы в environment.json каждого тренера. "
              "Награда проверяет итоговое число, а не все вычисления. Подбор DPO по dev ограничивает интерпретацию p-value; test accuracy неизвестна.",
              "", "## Test: только доступные показатели",""]
    for n,t in test_metrics.items():
        lines.append(f"- {n}: {t['n']} ID, доля извлекаемых ответов {pct(t['answer_share'])}, строгий формат {pct(t['strict_format_share'])}.")
    if len(test_metrics)!=3:
        lines.append("**НЕ ЗАВЕРШЕНО:** отсутствуют некоторые test predictions.")
    lines += ["", "## Использование ИИ",
              "ChatGPT использовался для подготовки кода, тестов, структуры экспериментов и черновика отчёта. Метрики получены из реальных генераций; ручные проверки и окончательная интерпретация должны быть выполнены автором."]
    report="\n".join(lines)+"\n"
    if len(report.split())>1500:
        raise RuntimeError("Report exceeds 1500 words; shorten manual reviews.")
    (root/"report.md").write_text(report,encoding="utf-8")
    print("Artifacts:",root,"manual reviews:",len(reviews),"test models:",len(test_metrics))
if __name__=="__main__":
    main()
