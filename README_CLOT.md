# C-LoT: Causal Landscape of Thoughts

C-LoT extends the original Landscape of Thoughts pipeline with causal-faithfulness scoring, repair, and evaluation. The original tasks still work unchanged:

```bash
python main.py --task sample
python main.py --task calculate
python main.py --task plot
python main.py --task all
```

## New Tasks

- `causal`: reads sampled traces and scores each reasoning step with counterfactual interventions.
- `causal_plot`: keeps the LoT landscape plots available and adds per-example causal score plots.
- `repair`: rewrites the most harmful step when harmfulness exceeds a threshold, then rechecks correctness.
- `evaluate`: aggregates causal and repair outputs into CSV and JSON summaries.
- `all_causal`: runs `sample`, `calculate`, `causal`, `causal_plot`, `repair`, and `evaluate`.

## Example Command

```bash
python main.py ^
  --task all_causal ^
  --model_name Qwen/Qwen2.5-7B-Instruct ^
  --dataset_name aqua ^
  --method cot ^
  --num_samples 8 ^
  --start_index 0 ^
  --end_index 200 ^
  --save_root exp_clot ^
  --output_dir figures/clot ^
  --local ^
  --local_api_key token-abc123 ^
  --port 8000 ^
  --replacement_mode adversarial ^
  --num_regen 5
```

## Causal Method

For each trace step, C-LoT computes answer probabilities from `model.get_perplexity(state, answers)` using a softmax over negative perplexity. It runs three interventions:

- Step deletion: remove the step and rescore the final answer.
- Step replacement: replace the step with an adversarial or unhelpful step and rescore.
- Prefix scoring/regeneration: keep the prefix through the step and estimate answer stability.

Each step stores `p_orig_gt`, `p_delete_gt`, `p_replace_gt`, `delete_effect`, `replace_effect`, `prefix_stability`, `prefix_std`, `causal_importance`, `harmfulness`, `faithfulness_score`, and `turning_point_score`.

## Output Structure

```text
{save_root}/{dataset_name}/
  thoughts/
    {model_short}--{method}--{dataset_name}--{example_id}.json
  distance_matrix/
    {model_short}--{method}--{dataset_name}--{example_id}.pkl
  causal/
    {model_short}--{method}--{dataset_name}--{example_id}.causal.json
  repair/
    {model_short}--{method}--{dataset_name}--{example_id}.repair.json
  tables/
    {model_short}--{method}--{dataset_name}--causal_traces.csv
    {model_short}--{method}--{dataset_name}--repair_traces.csv
    {model_short}--{method}--{dataset_name}--summary.csv
    {model_short}--{method}--{dataset_name}--summary.json
```

Figures are written under `--output_dir`. If static PNG export is unavailable, C-LoT writes an HTML figure with the same prefix.

## Compatibility

New sampling files store each trace as a dict with `trace_id`, `thoughts`, `raw_response`, `pred`, and `correctness`. `calculate.py` and plotting utilities normalize both this new format and the original `[thoughts, pred, correctness]` format.

Use `--overwrite` to recompute existing files. Use `--debug` for cheap deterministic causal scoring during smoke tests.
