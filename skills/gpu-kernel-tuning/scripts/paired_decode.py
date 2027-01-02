"""Compare alternating server replays. Inputs are PREFIX-INDEX.json chat completions."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median, mean

def read(prefix, index):
    data = json.loads(Path(f"{prefix}-{index}.json").read_text(encoding="utf-8"))
    reply, = data["choices"]
    answer = reply["message"]
    usage = data["usage"]
    rate = float(data["timings"]["predicted_per_second"])
    if (not math.isfinite(rate) or rate <= 0 or usage["completion_tokens"] <= 0
            or reply["finish_reason"] not in ("stop", "length")
            or not answer.get("content")):
        raise ValueError(f"Invalid reply in {prefix}-{index}.json")
    return usage["prompt_tokens"], rate, (answer, usage["completion_tokens"], reply["finish_reason"])

def report(pairs, indices, output=None):
    rows = []
    for pair,(a,b) in enumerate(pairs,1):
        for index in indices:
            n,x,left = read(a,index)
            m,y,right = read(b,index)
            if n != m:
                raise ValueError(f"Prompt lengths differ in pair {pair}, request {index}")
            rows.append(dict(pair=pair,request=index,prompt_tokens=n,baseline=x,candidate=y,
                             same=int(left==right),tokens_a=left[1],tokens_b=right[1]))
    if output:
        with Path(output).open("w",encoding="utf-8",newline="") as stream:
            out=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    for label,subset in [("all", rows),("matching", [r for r in rows if r["same"]])]:
        grouped=[[r for r in subset if r["pair"]==j] for j in range(1,len(pairs)+1)]
        print(f"{label}: {len(subset)}/{len(rows)} replies, per round {[len(g) for g in grouped]}")
        if not all(grouped):
            print("No paired median because a round is empty")
            continue
        a,b=([mean(r[k] for r in g) for g in grouped] for k in ("baseline","candidate"))
        x,y=median(a),median(b)
        print(f"{x:.2f} -> {y:.2f} tok/s ({100*(y/x-1):+.2f}%), wins {sum(j>i for i,j in zip(a,b))}/{len(pairs)}")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair",nargs=2,action="append",required=True,metavar=("BASE","CANDIDATE"))
    parser.add_argument("--first",type=int,required=True)
    parser.add_argument("--last",type=int,required=True)
    parser.add_argument("--csv",help="Optional aggregate file with no response bodies")
    args=parser.parse_args()
    if args.first<0 or args.last<args.first:
        parser.error("Use an inclusive, nonnegative range")
    report(args.pair,range(args.first,args.last+1),args.csv)
