import sys, os
from functools import partial
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time
from pathlib import Path
import tempfile
import webbrowser
from exllamav3 import Generator, Job, model_init
from exllamav3.constants import PAGE_SIZE
from chat_templates import *
from chat_util import *
from chat_io import *
import torch
from chat_console import *
from chat_python import *
from safetensors.torch import save_file

def get_last_assistant_response(context: list[tuple[str, str | None]], fallback: str) -> str:
    for _, assistant_response in reversed(context):
        if assistant_response:
            return assistant_response
    return fallback

def write_svg_to_temp(svg: str) -> Path:
    path = Path(tempfile.gettempdir()) / "extracted_svg.svg"
    path.write_text(svg, encoding = "utf-8")
    return path

@torch.inference_mode()
def main(args):

    # Prompt format
    if args.modes:
        print("Available modes:")
        for k, v in prompt_formats.items():
            print(f" - {k:16} {v.description}")
        return
    if args.mode is not None and args.mode not in prompt_formats:
        print_error(f"Unknown prompt mode: {args.mode}")
        print("Available modes:")
        for k, v in prompt_formats.items():
            print(f" - {k:16} {v.description}")
        return

    user_name = args.user_name
    bot_name = args.bot_name
    multiline = args.multiline
    show_tps = not args.no_show_tps
    think = args.think
    last_input_ids = None
    assert not (args.think and args.no_think), "Cannot enable think and no_think modes at the same time"
    save_probs = args.probs

    # Load model
    model, config, cache, tokenizer, draft_model, draft_config, draft_cache = model_init.init(args)
    context_length = cache.max_num_tokens

    # Prompt format
    mode = args.mode
    if mode is None:
        mode = arch_prompt_formats.get(config.architecture)
        if mode is not None:
            print(f" -- Auto-selected prompt mode '{mode}' for {config.architecture} (override with -mode)")
        else:
            mode = "raw"
            print(f" !! No default prompt mode for {config.architecture}, falling back to '{mode}' (override with -mode, list with -modes)")

    prompt_format = prompt_formats[mode](user_name, bot_name)
    spc = {}
    if args.think_budget is not None:
        spc["thinking_budget"] = args.think_budget
    prompt_format.set_special(spc)
    system_prompt = prompt_format.default_system_prompt(think) if not args.system_prompt else args.system_prompt
    add_bos = prompt_format.add_bos()

    # Console
    if args.basic_console:
        read_input_fn = read_input_ptk
        streamer_cm = Streamer_basic
    elif prompt_format.is_harmony_like():
        read_input_fn = read_input_ptk
        streamer_cm = partial(Streamer_harmony, tags = prompt_format.harmony_tags())
    else:
        read_input_fn = read_input_ptk
        streamer_cm = Streamer_rich

    # Default max_response_tokens to half of cache_size, and clamp explicit values that exceed it
    if args.max_response_tokens is None:
        max_response_tokens = context_length // 2
    else:
        max_response_tokens = args.max_response_tokens
        if max_response_tokens > context_length // 2:
            max_response_tokens = context_length // 2
            print_error(
                f" !! --max_response_tokens {args.max_response_tokens} leaves no room in the cache "
                f"({context_length} tokens) for the system prompt and user messages. Reducing max response "
                f"tokens to {max_response_tokens}."
            )

    # Generator
    generator = Generator(
        model = model,
        cache = cache,
        tokenizer = tokenizer,
        draft_model = draft_model,
        draft_cache = draft_cache,
        num_draft_tokens = args.num_draft_tokens,
        ngram_match_min = args.ngram_match_min,
        hybrid_draft_tokens = args.hybrid_draft_tokens,
        ngram_corpus = args.ngram_corpus,
        dynamic_draft_tokens = args.dynamic_draft,
        sparse_draft_head = args.sparse_draft_head,
        draft_confidence = args.draft_confidence,
        cpu_cache_size = int(args.cpu_cache_size * 1024 ** 3),
        disk_cache_dir = args.disk_cache_dir,
        disk_cache_size = int(args.disk_cache_size * 1024 ** 3),
        recurrent_cache_size = int(args.recurrent_cache_size * 1024 ** 3),
        show_visualizer = args.visualize_cache,
        max_chunk_size = args.generator_chunk_size,
    )
    vra_last = None   # previous /vra report, for the delta column
    # Ignore missing tokens and empty stop strings, but keep token ID 0.
    stop_conditions = [sc for sc in prompt_format.stop_conditions(tokenizer) if sc is not None and sc != ""]
    stop_conditions.extend(e for e in config.eos_token_id_list if e is not None)

    # Sampler
    sampler = model_init.get_arg_sampler(args)

    # Single prompt mode
    single_prompt = args.prompt

    # Main loop
    print("\n" + col_sysprompt + system_prompt.strip() + col_default)
    context = []
    tt = prompt_format.thinktag()
    banned_strings = [tag for tag in tt if tag] if args.no_think else []
    response = ""
    last_tokens = None

    while True:

        # Amnesia mode
        if args.amnesia:
            context = []

        # Get user prompt
        enable_healing = False
        if single_prompt is not None:
            # This round, use provided prompt from cmdline
            user_prompt = single_prompt
            prefix = ""
            # Next round, exit
            single_prompt = "/x"
        else:
            try:
                user_prompt = read_input_fn(args, user_name, multiline)
                prefix = ""
            except KeyboardInterrupt:
                user_prompt = "/x"

        # Intercept commands
        num_completions = 1
        en_dis = { True: "Enabled", False: "Disabled" }
        if user_prompt.startswith("/"):
            c = user_prompt.strip().split(" ")
            match c[0]:

                # List commands
                case "/h":
                    print_info("\n".join([
                        "/b <source>        Random benchmark question",
                        "/ban               Edit banned strings list",
                        "/cat               Run Catbench 1.0",
                        "/cc                Copy last code block to clipboard",
                        "/cc <n>            Copy nth-last code block to clipboard",
                        "/clear             Clear context",
                        "/e                 Edit and resume last model response",
                        "/gm                Generator metrics",
                        "/load              Load stored session from ~/chat_py_session.json",
                        "/load <filename>   Load stored session from file",
                        "/mli               Toggle multiline input",
                        "/n <num> <prompt>  Generate <num> completions to <prompt> (streams first completion)",
                        "/nihs <num>        Insert an approximately <num> token long needle-in-haystack prompt",
                        "/ppt               Print page table",
                        "/probs             Set number of probs recorded (0 to disable), adds overhead",
                        "/python            Extract and run the longest code block in a bwrap sandbox",
                        "/r                 Rewind and repeat last prompt",
                        "/save              Save current session to ~/chat_py_session.json",
                        "/save <filename>   Save current session to file",
                        "/save_ids          Save last input IDs to last_ids.safetensors",
                        "/sp                Edit system prompt",
                        "/svg               Extract SVG from last response and open in browser",
                        "/t                 Tokenize context",
                        "/think             Toggle reasoning mode",
                        "/tps               Toggle tokens/second output",
                        "/vra               VRAM accounting per device, with deltas since the previous /vra",
                        "/x                 Exit",
                    ]))
                    continue

                # Exit app
                case "/x":
                    print_info("Exiting")
                    break

                # Random benchmark question
                case "/b":
                    source = c[1] if len(c) > 1 else None
                    sources = get_sample_sources()
                    if source and source.isnumeric():
                        i = int(source)
                        source = list(sources)[i - 1] if 1 <= i <= len(sources) else None
                    if source not in sources:
                        print_info(
                            "Available sample sources:\n\n" +
                            "\n".join([f"{i + 1}. {t}" for i, t in enumerate(get_sample_sources())])
                        )
                        continue
                    question = sample_question(source)
                    print_info(f"Question from {source}; multi-line mode, press Alt-Enter to submit or Ctrl-C to abort")
                    try:
                        user_prompt = read_input_fn(args, "Prompt", True, question)
                    except KeyboardInterrupt:
                        print_info("Aborted")
                        continue

                # Copy codeblock to clipboard
                case "/cc":
                    try:
                        b = int(c[1])
                    except:
                        b = 1
                    snippet = copy_last_codeblock(response, b)
                    if not snippet:
                        print_error("No code block found in last response")
                    else:
                        num_lines = len(snippet.split("\n"))
                        print_info(f"Copied {num_lines} line{'s' if num_lines > 1 else ''} to the clipboard")
                    continue

                # Toggle multiline mode
                case "/mli":
                    multiline = not multiline
                    print_info(f"{en_dis[multiline]} multiline mode")
                    continue

                # Clear context
                case "/clear":
                    context = []
                    print_info("Cleared context")
                    continue

                # Toggle TPS
                case "/tps":
                    show_tps = not show_tps
                    print_info(f"{en_dis[show_tps]} tokens/second output")
                    continue

                # Toggle reasoning
                case "/think":
                    think = not think
                    print_info(f"{en_dis[think]} reasoning mode")
                    continue

                # Retry last response
                case "/r":
                    if len(context) == 0:
                        print_error(f"No last prompt to replay")
                        continue
                    else:
                        user_prompt = context[-1][0]
                        context = context[:-1]

                # Edit last response
                case "/e":
                    if len(context) == 0:
                        print_error(f"Context is empty, nothing to edit")
                        continue
                    print_info("Press Alt-Enter to submit")
                    user_prompt = context[-1][0]
                    last_reply = context[-1][-1]
                    try:
                        prefix = read_input_fn(args, bot_name, True, last_reply)
                        context = context[:-1]
                        enable_healing = True
                    except KeyboardInterrupt:
                        print_info("Exiting")
                        break

                # Generator metrics
                case "/gm":
                    m = f"Page table: {generator.pagetable.metrics}"
                    if generator.cpu_page_cache is not None:
                        cpc = generator.cpu_page_cache
                        m += f"\nCPU cache: {cpc.metrics}"
                        m += f"\nCPU cache pages: {len(cpc)} / {cpc.max_slots} ({cpc.slot_size / 1024 ** 2:.2f} MB/page)"
                    print_info(m)
                    continue

                # Page table/cache
                case "/ppt":
                    print_info(generator.pagetable.dump_page_list())
                    continue

                # VRAM accounting (with deltas against the previous /vra)
                case "/vra":
                    from exllamav3.util.memory import vram_accounting, format_vram_report
                    vra_now = vram_accounting(model, cache, generator)
                    print()
                    print(format_vram_report(vra_now, previous = vra_last))
                    vra_last = vra_now
                    continue

                # Edit system prompt
                case "/sp":
                    print_info("Press Alt-Enter to submit")
                    try:
                        system_prompt = read_input_fn(args, "System prompt", True, system_prompt)
                        continue
                    except KeyboardInterrupt:
                        print_info("Exiting")
                        break

                # Edit banned strings
                case "/ban":
                    print_info("Write each string on a new line and enclose in \"double quotes\", press Alt-Enter to submit")
                    bans = "\n".join(f"\"{b}\"" for b in banned_strings)
                    try:
                        bans = read_input_fn(args, "Banned strings", True, bans)
                        bans = [b.strip() for b in bans.split("\n")]
                        bans = [b[1:-1] for b in bans if b.startswith("\"") and b.endswith("\"")]
                        d = len(bans) - len(banned_strings)
                        banned_strings = bans
                        if d < 0:
                            print_info(f"{-d} string(s) removed")
                        elif d > 0:
                            print_info(f"{d} string(s) added")
                        else:
                            print_info("Strings updated")
                        continue
                    except KeyboardInterrupt:
                        print_info("Exiting")
                        break

                # Save conversation
                case "/save":
                    if len(c) == 1:
                        c.append("~/chat_py_session.json")
                    save_session(c[1], system_prompt, banned_strings, context)
                    print_info(f"Saved session to: {c[1]}")
                    continue

                # Save IDs
                case "/save_ids":
                    if last_input_ids is None:
                        print_error(f"No IDs to save")
                        continue
                    d = {"ids": last_input_ids}
                    save_file(d, "last_ids.safetensors")
                    print_info(f"Saved IDs to last_ids.safetensors")
                    continue

                # Extract SVG from last response
                case "/svg":
                    svg = extract_svg(get_last_assistant_response(context, response))
                    if not svg:
                        print_error(f"No SVG block found in last response")
                    else:
                        path = write_svg_to_temp(svg)
                        print_info(f"Writing SVG to: {path}")
                        webbrowser.open(path.as_uri())
                    continue

                # Extract Python from last response and run it in Bubblewrap
                case "/python":
                    bwrap = find_bubblewrap()
                    if not bwrap:
                        print_error(bubblewrap_help())
                        continue

                    snippet = extract_longest_codeblock(get_last_assistant_response(context, response))
                    if not snippet:
                        print_error("No code block found in last response")
                        continue

                    lines = snippet.splitlines()
                    preview = "\n".join(f"{i + 1:>3} | {line}" for i, line in enumerate(lines[:10]))
                    if len(lines) > 10:
                        preview += f"\n    | ... ({len(lines) - 10} more lines)"
                    wayland = find_wayland_display()
                    backend = find_wayland_matplotlib_backend() if wayland else None
                    if wayland and backend.name != "Agg":
                        display_access = (
                            f" - Wayland display access is enabled using matplotlib's {backend.name} backend; "
                            "X11 remains unavailable.\n"
                        )
                    elif wayland:
                        display_access = (
                            " - Wayland display access is enabled, but no Wayland-native matplotlib backend "
                            "was found; matplotlib will remain headless.\n"
                        )
                    else:
                        display_access = " - No Wayland display is available; graphical libraries will run headless.\n"
                    warning = (
                        f"\n{col_error} WARNING! MODEL-GENERATED PYTHON IS ABOUT TO BE EXECUTED:{col_default}\n"
                        f"{preview}\n\n"
                        f" - The code will run in a Bubblewrap sandbox with no network, "
                        f"read-only access to the current Python environment, and a "
                        f"temporary writable directory.\n{display_access}\n"
                        f"Press Enter to execute or Esc to cancel"
                    )
                    print(warning, end = "", flush = True)
                    try:
                        with KeyReader() as keyreader:
                            keypress = keyreader.getkey(timeout = None)
                    except KeyboardInterrupt:
                        keypress = "\x1b"
                    print()

                    if keypress not in ("\n", "\r"):
                        print_info("Python execution canceled")
                        continue

                    print_info("Running Python snippet in Bubblewrap sandbox\n")
                    returncode, error = run_python_sandboxed(snippet)
                    if error:
                        print_error(error)
                    elif returncode:
                        print_error(f"Python exited with status {returncode}")
                    else:
                        print_info("Python exited successfully")
                    continue

                # Load conversation
                case "/load":
                    if len(c) == 1:
                        c.append("~/chat_py_session.json")
                    try:
                        (
                            system_prompt,
                            banned_strings,
                            context
                        ) = load_session(c[1])
                        print_info(f"Loaded session from: {c[1]}")
                    except:
                        print_error(f"Error loading {c[1]}")
                    continue

                # Print token IDs for last response
                case "/t":
                    if last_tokens is None:
                        print_error(f"No previous response to tokenize")
                        continue
                    print_tokens(last_tokens, tokenizer.get_id_to_piece_list())
                    continue

                # Catbench 1.0
                case "/cat":
                    user_prompt = "Write a python script that draws a cute kitten using matplotlib."

                # Enable/disable
                case "/probs":
                    n = c[1] if len(c) > 1 else "0"
                    if n.isnumeric():
                        save_probs = int(n)
                        if save_probs:
                            print_info(f"Saving top-{save_probs} probs per token.")
                        else:
                            print_info(f"Disabled probs")
                    else:
                        print_error("Invalid argument")
                    continue

                # Multiple completions test
                case "/n":
                    num_completions = int(c[1]) if len(c) > 1 else 1
                    user_prompt = " ".join(c[2:])

                # Needle in haystack prompt
                case "/nihs":
                    if len(c) != 2 or not c[1].isnumeric() or int(c[1]) < 1:
                        print_error("Usage: /nihs <num tokens>")
                        continue
                    target_tokens = int(c[1])
                    if target_tokens > context_length:
                        print_error(f"Requested length exceeds the {context_length}-token cache size")
                        continue
                    user_prompt, ref_value, best_tokens = make_haystack_prompt(target_tokens, tokenizer)
                    print_info(f"Generated {best_tokens}-token needle-in-haystack prompt, reference answer: {ref_value}")

                case _:
                    print_error(f"Unknown command: {c[0]}")
                    continue

        # Add to context
        context.append((user_prompt, None))

        # Tokenize context and trim from head if too long
        def get_input_ids(_prefix):
            if isinstance(prompt_format, PromptFormat_qwen4):
                ids_ = torch.tensor([prompt_format.format_ids(
                    tokenizer, system_prompt, context, think,
                    prefix = _prefix,
                    inject_thinktag = not _prefix and think and prompt_format.inject_thinktag(),
                )], dtype = torch.long)
            else:
                frm_context = prompt_format.format(system_prompt, context, think)
                if _prefix:
                    frm_context += _prefix
                elif think and prompt_format.thinktag()[0] is not None and prompt_format.inject_thinktag():
                    frm_context += prompt_format.thinktag()[0]
                ids_ = tokenizer.encode(frm_context, add_bos = add_bos, encode_special_tokens = True)
            exp_len_ = ids_.shape[-1] + max_response_tokens + 1
            return ids_, exp_len_

        def fits(_exp_len):
            # The job occupies whole cache pages
            return (_exp_len + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE <= context_length

        ids, exp_len = get_input_ids(prefix)
        if not fits(exp_len):
            # Drop about a third of the cache for hysteresis, then round by round in case that isn't
            # enough for a long user prompt
            start_len = ids.shape[-1]
            while len(context) > 1 and start_len - ids.shape[-1] < context_length // 3:
                context = context[1:]
                ids, exp_len = get_input_ids(prefix)
            while not fits(exp_len) and len(context) > 1:
                context = context[1:]
                ids, exp_len = get_input_ids(prefix)
            if not fits(exp_len):
                print_error(
                    f" !! Prompt needs {exp_len} tokens of cache (including {max_response_tokens} "
                    f"reserved for the response) but only {context_length} are available. Increase "
                    f"--cache_size or reduce --max_response_tokens."
                )
                context = context[:-1]
                continue

        last_input_ids = ids.clone()

        # Inference
        jobs = [Job(
            input_ids = ids,
            max_new_tokens =  max_response_tokens,
            stop_conditions = stop_conditions,
            sampler = sampler,
            banned_strings = banned_strings,
            token_healing = enable_healing,
            return_logits = save_probs > 0,
            stop_on_loop = True,
            decode_special_tokens = prompt_format.decode_special_tokens(),
            identifier = n,
        ) for n in range(num_completions)]
        generator.enqueue(jobs)
        saved_topk = []
        saved_probs = []
        saved_samples = []

        completions = ["" for _ in range(num_completions)]
        finished = []  # (time of the final result, final result) per completion

        # Stream response
        stop_reason = None
        with (
            KeyReader() as keyreader,
            streamer_cm(args, bot_name, tt[0], tt[1], args.updates_per_second, think) as s
        ):
            if prefix:
                s.stream(prefix)
            while generator.num_remaining_jobs():
                for r in generator.iterate():
                    bid = r.get("identifier", None)
                    if bid is None: continue
                    chunk = r.get("text", "")
                    completions[bid] += chunk
                    if r["eos"]:
                        finished.append((time.perf_counter(), r))
                    if bid != 0: continue
                    s.stream(chunk)
                    token_ids = r.get("token_ids")
                    if save_probs and "logits" in r:
                        logits = r["logits"]
                        probs = logits.softmax(dim = -1)
                        topk = probs.topk(k = save_probs)
                        saved_probs += list(x.flatten().tolist() for x in topk[0].split(1, 1))
                        saved_topk += list(x.flatten().tolist() for x in topk[1].split(1, 1))
                    if save_probs and token_ids is not None:
                        saved_samples += list(x.flatten().tolist() for x in token_ids.split(1, 1))
                    if token_ids is not None:
                        ids = torch.cat((ids, token_ids), dim = -1)
                    if r["eos"]:
                        stop_reason = r["eos_reason"]
                        if generator.num_remaining_jobs():
                            print_info("Completions pending")

                # Check for keypress while streaming
                keypress = keyreader.getkey()
                match keypress:
                    case "\x1b":
                        print(f"\n\n{col_error} !! Aborted.{col_default}")
                        for job in jobs:
                            generator.cancel(job)
                        r = None
                        break

        last_tokens = ids[0].tolist()

        if stop_reason == "max_new_tokens":
            print(f"\n{col_error} !! Response exceeded {max_response_tokens} tokens and was cut short.{col_default}")

        if stop_reason == "loop_detected":
            print(f"\n{col_error} !! Loop detected, generation stopped.{col_default}")

        if show_tps and r and "prompt_tokens" in r:
            prompt_tokens = r["prompt_tokens"]
            cached_tokens = r["cached_tokens"]
            new_ctx_tokens = prompt_tokens - cached_tokens
            prompt_tps = new_ctx_tokens / r["time_prefill"]
            new_tokens = r["new_tokens"]
            tps = new_tokens / r["time_generate"]
            rstr = f"\nContext: {col_info}{new_ctx_tokens:,}{col_default} new tokens at {col_info}{prompt_tps:.2f}{col_default} t/s"
            rstr += f" - {col_info}{cached_tokens:,}{col_default} tokens cached"
            rstr += f" - Generate: {col_info}{new_tokens:,}{col_default} tokens at {col_info}{tps:.2f}{col_default} t/s"
            if "accepted_draft_tokens" in r:
                dacc = r["accepted_draft_tokens"]
                drej = r["rejected_draft_tokens"]
                dtot = dacc + drej
                rstr += f" - Draft: {col_info}{dacc:,}{col_default} / {col_info}{dtot:,}{col_default} accepted"
                if dtot > 0:
                    rstr += f" ({col_info}{dacc/dtot*100.0:.2f}{col_default}%)"
            print(rstr)

        if save_probs:
            print_probs(saved_topk, saved_probs, saved_samples, tokenizer.get_id_to_piece_list())

        if args.debug:
            from pprint import pprint
            print()
            pprint(r, compact = True, indent = 4)
            print()

        if num_completions > 1:
            for i in range(num_completions):
                print_info(f"Completion {i+1} / {num_completions}")
                print("\n" + completions[i])

            # Aggregate generation throughput: all new tokens over the span from the first completion's first
            # generated token to the last completion's end (prefill excluded)
            if len(finished) == num_completions:
                total_tokens = sum(fr["new_tokens"] for _, fr in finished)
                span = max(t for t, _ in finished) - min(t - fr["time_generate"] for t, fr in finished)
                if span > 0:
                    print(
                        f"\nBatch: {col_info}{num_completions}{col_default} completions, "
                        f"{col_info}{total_tokens:,}{col_default} tokens in {col_info}{span:.2f}{col_default} s, "
                        f"{col_info}{total_tokens / span:.2f}{col_default} t/s aggregate"
                    )

        # Add response to context
        response = s.all_text.strip()

        # Optionally save output
        if args.save:
            sr = response
            if sr and args.save_svg:
                sr = extract_svg(sr)
                if sr: print_info(f"Found SVG: {len(sr)} characters")
                else: print_error(f"No SVG block found")
            if sr:
                print_info(f"Writing response to: {args.save}")
                with open(args.save, "w") as f:
                    f.write(sr)
            else:
                print_info(f"Nothing to write")

        context[-1] = (user_prompt, response)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev = False)
    model_init.add_args(
        parser,
        cache = True,
        add_sampling_args = True,
        add_draft_model_args = True,
        default_cache_size = 32768,
        default_autosplit_max_batch_size = 1
    )
    parser.add_argument("-mode", "--mode", type = str, help = "Prompt mode (auto-selected from architecture if omitted)", default = None)
    parser.add_argument("-modes", "--modes", action = "store_true", help = "List available prompt modes and exit")
    parser.add_argument("-un", "--user_name", type = str, default = "User", help = "User name (raw mode only)")
    parser.add_argument("-bn", "--bot_name", type = str, default = "Assistant", help = "Bot name (raw mode only)")
    parser.add_argument("-mli", "--multiline", action = "store_true", help = "Enable multi line input (use Alt-Enter to submit input)")
    parser.add_argument("-sp", "--system_prompt", type = str, help = "Use custom system prompt")
    parser.add_argument("-maxr", "--max_response_tokens", type = int, default = None, help = "Max tokens per response, default = half of --cache_size")
    parser.add_argument("-basic", "--basic_console", action = "store_true", help = "Use basic console output (no markdown and fancy prompt input")
    parser.add_argument("-think", "--think", action = "store_true", help = "Use (very simplistic) reasoning template and formatting")
    parser.add_argument("-no_think", "--no_think", action = "store_true", help = "Suppress think tags (won't necessarily stop reasoning model from reasoning anyway)")
    parser.add_argument("-think_budget", "--think_budget", type = int, help = "Thinking budget for supported models", default = None)
    parser.add_argument("-amnesia", "--amnesia", action = "store_true", help = "Forget context with every new prompt")
    parser.add_argument("-tps", "--show_tps", action = "store_true", help = "Show tokens/second after every reply (enabled by default; kept for compatibility)")
    parser.add_argument("-no_tps", "--no_show_tps", action = "store_true", help = "Disable tokens/second output after every reply")
    parser.add_argument("-probs", "--probs", type = int, help = "Sample top-K raw probabilities per token, adds overhead", default = 0)
    parser.add_argument("-prompt", "--prompt", type = str, help = "Run single prompt, then exit")
    parser.add_argument("-save", "--save", type = str, help = "Save output to file (use with --prompt)")
    parser.add_argument("-save_svg", "--save_svg", action = "store_true", help = "Extract SVG from response (use with --save)")
    parser.add_argument("-dbg", "--debug", action = "store_true", help = "Print extra debug stuff")
    parser.add_argument("-ups", "--updates-per-second", type = int, help = "Max number of console updates per second (markdown console), default: 30", default = 30)
    parser.add_argument("-vis", "--visualize_cache", action = "store_true", help = "Show cache visualizer (slow)")
    parser.add_argument("-gcs", "--generator_chunk_size", type = int, default = 2048, help = "Maximum prompt-prefill chunk size, default = 2048")
    _args = parser.parse_args()
    main(_args)
