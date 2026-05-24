import sys
from typing import Optional
try:
    from fire import Fire
except ModuleNotFoundError:
    def _coerce_cli_value(value):
        if isinstance(value, str):
            lowered = value.lower()
            if lowered in {"true", "false"}:
                return lowered == "true"
            try:
                return int(value)
            except ValueError:
                try:
                    return float(value)
                except ValueError:
                    return value
        return value

    def Fire(component):
        kwargs = {}
        args = sys.argv[1:]
        idx = 0
        while idx < len(args):
            arg = args[idx]
            if arg.startswith("--"):
                key = arg[2:].replace("-", "_")
                if idx + 1 < len(args) and not args[idx + 1].startswith("--"):
                    kwargs[key] = _coerce_cli_value(args[idx + 1])
                    idx += 2
                else:
                    kwargs[key] = True
                    idx += 1
            elif "task" not in kwargs:
                kwargs["task"] = arg
                idx += 1
            else:
                idx += 1
        return component(**kwargs)

def main(
    task: str = 'all',
    model_name: str = 'meta-llama/Meta-Llama-3-8B-Instruct-Lite',
    port: int = 8000,
    dataset_name: str = 'dummy',
    data_path: str = './lot/data/dummy.jsonl',
    method: str = 'cot',
    num_samples: int = 5,
    start_index: int = 0,
    end_index: int = 4,
    prompt_file: Optional[str] = None,
    max_tokens: int = 2048,
    plot_type: str = 'method',
    save_root: str = "demo_data",
    output_dir: str = "figures/landscape",
    local: bool = False,
    local_api_key: str = "token-abc123",
    options_field: str = "options",
    question_field: str = "question",
    replacement_mode: str = "adversarial",
    num_regen: int = 1,
    repair_threshold: float = 0.05,
    overwrite: bool = False,
    debug: bool = False,
    **kwargs
):
    """
    Main function to run the entire pipeline: sampling, calculating, and plotting.
    
    Args:
        task (str): Task to perform ('sample', 'calculate', 'plot', or 'all').
        model_name (str): Name of the model to use.
        port (int): Port for the API server.
        dataset_name (str): Name of the dataset to use.
        data_path (str): Path to the dataset file.
        method (str): Method to use for reasoning (cot, standard, tot, mcts).
        num_samples (int): Number of samples to generate per example.
        start_index (int): Index of the first example to process.
        end_index (int): Index of the last example to process.
        prompt_file (Optional[str]): Path to a prompt file for the algorithm.
        max_tokens (int): Maximum number of tokens for model responses.
        plot_type (str): Type of plot ('method', 'model',).
        save_root (str): Root directory to save results.
        output_dir (str): Directory for output figures.
        local (bool): Whether to use local server.
        local_api_key (str): API key for the local server.
        options_field (str): Field name for the options in the dataset.
        question_field (str): Field name for the question in the dataset.
        **kwargs: Additional keyword arguments passed from command line.
    """
    # Check if help flag is provided
    if '--help' in sys.argv or '-h' in sys.argv:
        print("Landscape of Thoughts (lot) - A tool for visualizing LLM reasoning processes\n")
        print("Usage: lot [OPTIONS] [ARGS]...\n")
        print("Options:")
        print("  --task TEXT               Task: sample, calculate, plot, all, causal, causal_plot, repair, evaluate, all_causal")
        print("  --model_name TEXT         Name of the model to use")
        print("  --port INTEGER            Port for the API server")
        print("  --dataset_name TEXT       Name of the dataset to use")
        print("  --data_path TEXT          Path to the dataset file")
        print("  --method TEXT             Method for reasoning (cot, standard, tot, mcts)")
        print("  --num_samples INTEGER     Number of samples per example")
        print("  --start_index INTEGER     Index of the first example to process")
        print("  --end_index INTEGER       Index of the last example to process")
        print("  --prompt_file TEXT        Path to a prompt file")
        print("  --max_tokens INTEGER      Maximum tokens for model responses")
        print("  --plot_type TEXT          Type of plot ('method', 'model')")
        print("  --save_root TEXT          Root directory to save results")
        print("  --output_dir TEXT         Directory for output figures")
        print("  --local                   Whether to use local server")
        print("  --local_api_key TEXT      API key for local server")
        print("  --options_field TEXT      Field name for the options in the dataset")
        print("  --question_field TEXT     Field name for the question in the dataset")
        print("  --replacement_mode TEXT   Causal replacement mode (adversarial, neutral, shuffle, empty)")
        print("  --num_regen INTEGER       Prefix regeneration count for causal stability")
        print("  --repair_threshold FLOAT  Harmfulness threshold for causal repair")
        print("  --overwrite               Recompute existing output files")
        print("  --debug                   Run debug paths with cheap deterministic scoring where supported")
        print("  --help                    Show this help message and exit")
        return True

    # Print received arguments for debugging
    print(f"RECEIVED ARGUMENTS:")
    print(f"==> task: {task}")
    print(f"==> model_name: {model_name}")
    print(f"==> dataset_name: {dataset_name}")
    print(f"==> data_path: {data_path}")
    print(f"==> method: {method}")
    print(f"==> num_samples: {num_samples}")
    print(f"==> start_index: {start_index}")
    print(f"==> end_index: {end_index}")
    print(f"==> save_root: {save_root}")
    print(f"==> replacement_mode: {replacement_mode}")
    print(f"==> num_regen: {num_regen}")
    print(f"==> repair_threshold: {repair_threshold}")
    print(f"==> overwrite: {overwrite}")
    print(f"==> debug: {debug}")
    if kwargs:
        print("==> Additional arguments:")
        for key, value in kwargs.items():
            print(f"====> {key}: {value}")
    
    # Validate task
    valid_tasks = [
        'sample',
        'calculate',
        'plot',
        'all',
        'causal',
        'causal_plot',
        'repair',
        'evaluate',
        'all_causal',
    ]
    if task not in valid_tasks:
        raise ValueError(f"Invalid task: {task}. Must be one of {valid_tasks}")
    
    # Prepare common keyword arguments for all tasks
    common_kwargs = {
        'model_name': model_name,
        'dataset_name': dataset_name,
        'data_path': data_path,
        'method': method,
        'start_index': start_index,
        'end_index': end_index,
        'save_root': save_root,
        'local': local,
        'local_api_key': local_api_key,
        'overwrite': overwrite,
        'debug': debug,
    }
    
    # Add any additional kwargs passed from command line
    common_kwargs.update(kwargs)
    
    # Run the specified task(s)
    run_sample = task in {'sample', 'all', 'all_causal'}
    run_calculate = task in {'calculate', 'all', 'all_causal'}
    run_plot = task in {'plot', 'all'}
    run_causal = task in {'causal', 'all_causal'}
    run_causal_plot = task in {'causal_plot', 'all_causal'}
    run_repair = task in {'repair', 'all_causal'}
    run_evaluate = task in {'evaluate', 'all_causal'}

    if run_sample:
        from lot import sample

        print("="*50)
        print("RUNNING SAMPLING TASK")
        print("="*50)
        
        # Add sample-specific arguments
        sample_kwargs = common_kwargs.copy()
        sample_kwargs.update({
            'port': port,
            'num_samples': num_samples,
            'prompt_file': prompt_file,
            'max_tokens': max_tokens,
            'options_field': options_field,
            'question_field': question_field
        })
        
        sample(**sample_kwargs)
    
    if run_calculate:
        from lot import calculate

        print("="*50)
        print("RUNNING CALCULATION TASK")
        print("="*50)
        
        # Use common arguments for calculate task
        calculate_kwargs = common_kwargs.copy()
        calculate_kwargs.update({
            'port': port,
            'max_tokens': max_tokens,
            'options_field': options_field,
            'question_field': question_field,
        })
        
        calculate(**calculate_kwargs)
    
    if run_plot:
        from lot import plot

        print("="*50)
        print("RUNNING PLOTTING TASK")
        print("="*50)
        
        # Extract model name without path for plotting
        model_name_short = model_name.split("/")[-1] if "/" in model_name else model_name
        
        # Add plot-specific arguments
        plot_kwargs = {
            'model_name': model_name_short,
            'dataset_name': dataset_name,
            'method': method,
            'plot_type': plot_type,
            'save_root': save_root,
            'output_dir': output_dir
        }
        
        plot(**plot_kwargs)

    if run_causal:
        from lot import causal_calculate

        print("="*50)
        print("RUNNING CAUSAL SCORING TASK")
        print("="*50)

        causal_kwargs = common_kwargs.copy()
        causal_kwargs.update({
            'port': port,
            'max_tokens': max_tokens,
            'answer_field': kwargs.get('answer_field', 'correct'),
            'options_field': options_field,
            'question_field': question_field,
            'replacement_mode': replacement_mode,
            'num_regen': num_regen,
        })
        causal_calculate(**causal_kwargs)

    if run_causal_plot:
        from lot import causal_plot

        print("="*50)
        print("RUNNING CAUSAL PLOTTING TASK")
        print("="*50)

        causal_plot_kwargs = {
            'model_name': model_name,
            'dataset_name': dataset_name,
            'method': method,
            'plot_type': plot_type,
            'save_root': save_root,
            'output_dir': output_dir,
            'start_index': start_index,
            'end_index': end_index,
            'include_lot_landscape': True,
            'overwrite': overwrite,
            'debug': debug,
        }
        causal_plot(**causal_plot_kwargs)

    if run_repair:
        from lot import causal_repair

        print("="*50)
        print("RUNNING CAUSAL REPAIR TASK")
        print("="*50)

        repair_kwargs = common_kwargs.copy()
        repair_kwargs.update({
            'port': port,
            'max_tokens': max_tokens,
            'answer_field': kwargs.get('answer_field', 'correct'),
            'options_field': options_field,
            'question_field': question_field,
            'repair_threshold': repair_threshold,
        })
        causal_repair(**repair_kwargs)

    if run_evaluate:
        from lot import causal_evaluate

        print("="*50)
        print("RUNNING CAUSAL EVALUATION TASK")
        print("="*50)

        evaluate_kwargs = {
            'model_name': model_name,
            'dataset_name': dataset_name,
            'method': method,
            'start_index': start_index,
            'end_index': end_index,
            'save_root': save_root,
            'overwrite': True,
            'debug': debug,
        }
        causal_evaluate(**evaluate_kwargs)
    
    print("="*50)
    print("ALL TASKS COMPLETED")
    print("="*50)
    return True

if __name__ == "__main__":
    Fire(main) 
