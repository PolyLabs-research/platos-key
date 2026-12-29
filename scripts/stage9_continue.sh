#!/usr/bin/env bash
# Local, serial continuation of D33. Start in the repo root, pinned to one core.
# Checkpoint the language models, then build the comparison index. No network access.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PK_TARGET_C=82
py=.venv/bin/python
exec 9>data/stage9/continue.lock
flock -n 9 || { echo 'Another continuation is running'; exit 1; }
head=$(git rev-parse HEAD)
clean_tree() {
    [[ $(git rev-parse HEAD) == "$head" && -z $(git status --porcelain) ]] ||
        { echo 'Source tree changed, stopping'; exit 1; }
    git diff --exit-code 9e1b932 -- docs/predictions/stage9.{md,json} platos_key/inputs/meaning_{layers,prompts}.json
    [[ ! -e docs/data/stage9/read1 ]] || { echo 'Reading already exists'; exit 1; }
}
clean_tree
echo "$(date -u -Iseconds) starting $head"
for model in granite2 smol1.7 falcon3; do
    for key in article bare; do
        if [[ $key == bare ]]; then kind=mean; else kind=last; fi
        stem=$key-$kind-$model.npy
        if [[ -e data/stage9/space/test-$stem && -e data/stage9/space/fresh-$stem ]]; then continue; fi
        clean_tree
        echo "$(date -u -Iseconds) validating $model $key"
        "$py" -u -m experiments.stage9_resume check --gpu --model "$model" --key "$key"
        for which in test fresh; do
            file=data/stage9/space/$which-$stem
            for ((round=0; round<16; round++)); do
                if [[ -e "$file" ]]; then break; fi
                clean_tree
                echo "$(date -u -Iseconds) $which $model $key block group $round"
                "$py" -u -m experiments.stage9_resume index --blocks 24 --model "$model" --key "$key" --list "$which"
                sleep 15
            done
            [[ -e "$file" ]] || { echo "Missing $file"; exit 1; }
        done
    done
done
clean_tree
echo "$(date -u -Iseconds) embedder and integrity checks"
"$py" -u -m experiments.stage9_resume verify
clean_tree
echo "$(date -u -Iseconds) reading once, $head"
"$py" -u -m experiments.stage9 read read1
[[ $(git rev-parse HEAD) == "$head" ]] || exit 1
result=docs/data/stage9/read1
git add -- "$result/result.json"
git commit --only -m "Stage 9: record the registered reading before judging it" -- "$result/result.json"
"$py" -u -m experiments.stage9 judge read1
"$py" -m experiments.stage9_report
git add -- "$result/judged.json" "$result/summary.md"
git commit --only -m "Stage 9: judge the reading against the 23 registered thresholds" -- "$result/judged.json" "$result/summary.md"
echo "$(date -u -Iseconds) done"
