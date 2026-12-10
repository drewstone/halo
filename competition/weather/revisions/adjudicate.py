"""Verify every frame receipt and test the precommitted held-out comparisons."""
import argparse
import collections
import csv
import hashlib
import io
import json
import random
from pathlib import Path


HERE=Path(__file__).resolve().parent
sha=lambda data:hashlib.sha256(data).hexdigest()
rows=lambda path:[json.loads(x) for x in path.read_bytes().splitlines()]
read=lambda path:json.loads(path.read_bytes())


def comparison(arms,challenger,reference):
    from statistics import mean
    totals=collections.defaultdict(int); by_message=[]
    for left,right in zip(arms[challenger],arms[reference],strict=True):
        assert left["forecast_id"]==right["forecast_id"] and left["target_sha256"]==right["target_sha256"]
        if left["kind"]=="seed":continue
        change=right["frame_bytes"]-left["frame_bytes"]
        totals[left["office"]]+=change;by_message.append(change)
    values=[totals[k] for k in sorted(totals)]
    rng=random.Random(42);boot=sorted(sum(rng.choices(values,k=len(values))) for _ in range(10000))
    def quantile(percent):
        frac=(len(boot)-1)*percent;lo=int(frac)
        return boot[lo]+(frac-lo)*(boot[min(lo+1,len(boot)-1)]-boot[lo])
    return {"challenger":challenger,"reference":reference,"reference_minus_challenger_revision_bytes":sum(values),
            "office_positive":sum(v>0 for v in values),"office_negative":sum(v<0 for v in values),
            "office_ties":sum(v==0 for v in values),"mean_bytes_saved_per_revision":mean(by_message),
            "forecast_positive":sum(v>0 for v in by_message),"forecast_negative":sum(v<0 for v in by_message),
            "forecast_ties":sum(v==0 for v in by_message),"office_cluster_ci_95_total_revision_bytes":[quantile(.025),quantile(.975)]}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("run",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    protocol=read(HERE/"protocol.json");manifest=rows(a.manifest)
    expected=list(dict.fromkeys([protocol["primary"],*protocol["attribution_baselines"],*protocol["direct_secondary"],*protocol["classical_comparators"]]))
    rec={};cases={};a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/"frames.csv").open("w",newline="") as h:
        writer=csv.writer(h,lineterminator="\n")
        writer.writerow(["arm","office","forecast_id","role","prior_sha256","source_sha256","frame_bytes","frame_sha256","restored_sha256","mode"])
        for arm in expected:
            d=a.run/arm
            item=read(d/"receipt.json");case=rows(d/"per-message.jsonl")
            assert sha((d/"per-message.jsonl").read_bytes())==item["per_message_sha256"]
            assert sha((d/"receiver.tar.xz").read_bytes())==item["receiver_sha256"]
            assert (d/"receiver.tar.xz").stat().st_size==item["receiver_bytes"]
            all_bytes=(d/"updates.bin").read_bytes();assert sha(all_bytes)==item["wire_sha256"]
            stream=io.BytesIO(all_bytes);seen={}
            for c,source in zip(case,manifest,strict=True):
                data=stream.read(c["frame_bytes"])
                assert c["frame_sha256"]==sha(data) and c["target_sha256"]==source["sha256"]==c["restored_sha256"]
                assert c["prior_sha256"]==seen.get(c["office"]) and c["office"]==source["group"]
                seen[c["office"]]=source["sha256"]
                assert c["frame_bytes"]>=20 and c["charged_header_bytes"]==20
                writer.writerow([arm,c["office"],c["forecast_id"],c["kind"],c["prior_sha256"],c["target_sha256"],c["frame_bytes"],
                                 c["frame_sha256"],c["restored_sha256"],c["mode"]])
            assert stream.read()==b"" and len(case)==item["exact_decodes"]==len(manifest)
            assert item["total_frames_bytes"]==len(all_bytes)==item["initial_seed_frame_bytes"]+item["revision_frame_bytes"]
            assert item["one_install_total_bytes"]==item["receiver_bytes"]+len(all_bytes)
            rec[arm]=item;cases[arm]=case
    for pair in (("pooled-trained-stack","pooled-pretrained-stack"),("pooled-trained-q8","pooled-pretrained-q8")):
        left,right=[rec[name]["receiver_members_sha256"] for name in pair]
        assert left.keys()==right.keys() and [k for k in left if left[k]!=right[k]]==["model.q8"]
    comparisons=[comparison(cases,protocol["primary"],control) for control in protocol["attribution_baselines"]]
    comparisons += [comparison(cases,"pooled-trained-q8",base) for base in ("pooled-pretrained-q8","pooled-no-model")]
    ranked=sorted(protocol["classical_comparators"],key=lambda k:rec[k]["one_install_total_bytes"])
    result={"protocol_sha256":sha((HERE/"protocol.json").read_bytes()),"manifest_sha256":sha(a.manifest.read_bytes()),"cases":len(manifest),
            "source_bytes":sum(x["bytes"] for x in manifest),"offices":len({x["group"] for x in manifest}),
            "round_trips":sum(x["exact_decodes"] for x in rec.values()),"frames_csv_sha256":sha((a.output/"frames.csv").read_bytes()),
            "arms":rec,"registered_comparisons":comparisons,"lowest_conventional_cold":ranked[0],
            "lowest_conventional_updates":min(protocol["classical_comparators"],key=lambda k:rec[k]["revision_frame_bytes"]),
            "trained_stack_minus_lowest_conventional_cold_bytes":rec[protocol["primary"]]["one_install_total_bytes"]-rec[ranked[0]]["one_install_total_bytes"]}
    (a.output/"results.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="arms"}))
