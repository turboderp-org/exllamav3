
class PromptFormat:
    def __init__(self, user_name, bot_name):
        self.user_name = user_name
        self.bot_name = bot_name
    def set_special(self, spc: dict):
        pass
    def default_system_prompt(self, think):
        raise NotImplementedError()
    def format(self, system_prompt, messages, think):
        raise NotImplementedError()
    def add_bos(self):
        raise NotImplementedError()
    def thinktag(self):
        return "<think>", "</think>"
    def is_harmony_like(self):
        return False
    def harmony_tags(self):
        # None: Streamer_harmony keeps its GPT-OSS default tags
        return None
    def inject_thinktag(self):
        return True
    def decode_special_tokens(self):
        # True for formats whose output structure is made of tokens the tokenizer marks special, which the
        # streamer and format() then need to see in the text
        return False


class PromptFormat_raw(PromptFormat):
    description = "Model-agnostic mode simulating a raw chatlog"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"This is a conversation between a helpful AI assistant " +
            (f"named {self.bot_name} " if self.bot_name != "Assistant" else "") +
            (f"and a user named {self.user_name}." if self.user_name != "User" else """and a user.""")
        )

    def format(self, system_prompt, messages, think):
        context = system_prompt + "\n"
        for (u, a) in messages:
            context += f"{self.user_name}: {u}\n"
            context += f"{self.bot_name}:"
            if a is not None:
                context += f"{a}\n"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            self.user_name + ":",
            self.user_name[0:1] + ":",
            self.user_name.upper() + ":",
            self.user_name.lower() + ":",
            tokenizer.eos_token_id
        ]


class PromptFormat_llama3(PromptFormat):
    description = "Llama3-instruct models"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            """Assist users with tasks and answer questions to the best of your knowledge. Provide helpful and informative """
            """responses. Be conversational and engaging. If you are unsure or lack knowledge on a topic, admit it and try """
            """to find the answer or suggest where to find it. Keep responses concise and relevant. Follow ethical """
            """guidelines and promote a safe and respectful interaction."""
        )

    def format(self, system_prompt, messages, think):
        context = f"<|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>"
        for (u, a) in messages:
            context += f"<|start_header_id|>user<|end_header_id|>\n\n{u}<|eot_id|>"
            context += f"<|start_header_id|>assistant<|end_header_id|>\n\n"
            if a is not None: context += f"{a}<|eot_id|>"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|eot_id|>"),
            tokenizer.single_id("<|start_header_id|>")
        ]


class PromptFormat_chatml(PromptFormat):
    description = "ChatML format, as used by e.g. Qwen"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"You are a helpful AI assistant."
        )

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        for (u, a) in messages:
            context += f"<|im_start|>user\n{u}<|im_end|>\n"
            context += f"<|im_start|>assistant\n"
            if a is not None: context += f"{a}<|im_end|>\n"
        return context

    def add_bos(self):
        return False

    def thinktag(self):
        return "<think>\n", "</think>"

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|im_end|>"),
            """<|im_end|>"""
        ]


class PromptFormat_mimo(PromptFormat):
    description = "MiMo (ChatML variant)"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"You are a helpful AI assistant."
        )

    def format(self, system_prompt, messages, think):
        # MiMo quirk: no newline after <|im_end|>
        context = ""
        if system_prompt:
            context += f"<|im_start|>system\n{system_prompt}<|im_end|>"
        for (u, a) in messages:
            context += f"<|im_start|>user\n{u}<|im_end|>"
            context += f"<|im_start|>assistant\n"
            if a is None and not think:
                # Closed think tags to disable thinking
                context += "<think></think>"
            if a is not None: context += f"{a}<|im_end|>"
        return context

    def add_bos(self):
        return False

    def thinktag(self):
        # Also no newline after <think>
        return "<think>", "</think>"

    def inject_thinktag(self):
        # Model decides in reasoning mode
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|im_end|>"),
            """<|im_end|>"""
        ]


class PromptFormat_qwen35(PromptFormat):
    description = "Qwen3.5 format, reasoning-aware ChatML"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"You are a helpful AI assistant."
        )

    def format(self, system_prompt, messages, think):
        context = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        for (u, a) in messages:
            context += f"<|im_start|>user\n{u}<|im_end|>\n"
            context += f"<|im_start|>assistant\n"
            if a is not None:
                context += f"{a}<|im_end|>\n"
            elif not think:
                context += f"<think>\n\n</think>\n\n"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|im_end|>"),
            """<|im_end|>"""
        ]

    def thinktag(self):
        return "<think>\n", "</think>"


class PromptFormat_qwen4(PromptFormat):
    description = "Qwen4 format, ChatML with a reasoning effort setting"

    # Follows the reference encoder (encoding_qwen4.py in the model repo): every prompt opens with a system turn
    # stating the reasoning effort, and a system prompt is a turn of its own after it. Think blocks are tight,
    # without the newlines of Qwen3.5, and every completed assistant turn carries one, empty here since the
    # stored context drops the reasoning

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return ""

    def format(self, system_prompt, messages, think):
        context = f"<|im_start|>system\nReasoning effort is set to {'high' if think else 'off'}.<|im_end|>\n"
        if system_prompt:
            context += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        for (u, a) in messages:
            context += f"<|im_start|>user\n{u}<|im_end|>\n"
            context += f"<|im_start|>assistant\n"
            if a is not None:
                context += f"<think></think>{a}<|im_end|>\n"
            elif not think:
                context += f"<think></think>"
        return context

    def format_ids(self, tokenizer, system_prompt, messages, think, prefix = "", inject_thinktag = False):
        """Encode protocol markers as IDs while keeping message text literal."""
        ids = []
        pending_text = ""

        def flush_text():
            nonlocal pending_text
            if pending_text:
                ids.extend(tokenizer.encode(pending_text, encode_special_tokens = False)[0].tolist())
                pending_text = ""

        def control(piece):
            flush_text()
            ids.append(tokenizer.single_id(piece))

        def text(piece):
            nonlocal pending_text
            pending_text += piece

        def start(role, content):
            control("<|im_start|>")
            text(f"{role}\n")
            flush_text()
            text(content)

        def end():
            control("<|im_end|>")
            text("\n")

        start("system", f"Reasoning effort is set to {'high' if think else 'off'}.")
        end()
        if system_prompt:
            start("system", system_prompt)
            end()

        for user, assistant in messages:
            start("user", user)
            end()
            start("assistant", "")
            if assistant is not None:
                control("<think>")
                control("</think>")
                text(assistant)
                end()
            elif not think:
                control("<think>")
                control("</think>")

        if prefix:
            text(prefix)
        elif inject_thinktag:
            control("<think>")

        flush_text()
        return ids

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|im_end|>"),
            """<|im_end|>"""
        ]

    def thinktag(self):
        return "<think>", "</think>"


class PromptFormat_phi(PromptFormat):
    description = "Phi3/Phi4 instruct models (note, some Phi4 models use ChatML)"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"You are a helpful AI assistant."
        )

    def format(self, system_prompt, messages, think):
        context = f"<|system|>\n{system_prompt}<|end|>\n"
        for (u, a) in messages:
            context += f"<|user|>\n{u}<|end|>\n"
            context += f"<|assistant|>\n"
            if a is not None: context += f"{a}<|end|>\n"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|end|>"),
        ]


class PromptFormat_glm(PromptFormat):
    description = "ChatGLM(4) models"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"You are a helpful AI assistant."
        )

    def format(self, system_prompt, messages, think):
        context = f"[gMASK]<sop>"
        if think:
            context += "<|system|>Reasoning Effort: High"
        context += f"<|system|>{system_prompt}"
        for (u, a) in messages:
            context += f"<|user|>\n{u}"
            context += f"<|assistant|>\n"
            if a is not None: context += f"{a}"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|user|>"),
            tokenizer.single_id("</answer>"),
            tokenizer.single_id("<|observation|>"),
        ]


class PromptFormat_mistral(PromptFormat):
    description = "Mistral-instruct models (v3)"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            """You are a helpful AI assistant."""
        )

    def format(self, system_prompt, messages, think):
        context = ""
        first = True
        for (u, a) in messages:
            if first:
                context += f"[INST] {system_prompt}\n\n{u}[/INST]"
                first = False
            else:
                context += f"[INST] {u}[/INST]"
            if a is not None: context += f" {a}</s>"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id
        ]


class PromptFormat_mistral3(PromptFormat):
    description = "Mistral3/Ministral-instruct models"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            """You are a helpful AI assistant."""
        )

    def format(self, system_prompt, messages, think):
        context = f"[SYSTEM_PROMPT]{system_prompt}[/SYSTEM_PROMPT]"
        context += \
            """[MODEL_SETTINGS]{"reasoning_effort": "{high}"}[/MODEL_SETTINGS]""" if think else \
            """[MODEL_SETTINGS]{"reasoning_effort": "{none}"}[/MODEL_SETTINGS]"""
        for (u, a) in messages:
            context += f"[INST]{u}[/INST]"
            if a is not None: context += f"{a}"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id
        ]

    def thinktag(self):
        return "[THINK]", "[/THINK]"


class PromptFormat_gemma(PromptFormat):
    description = "Gemma"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return ""

    def format(self, system_prompt, messages, think):
        context = ""
        for (u, a) in messages:
            context += f"<start_of_turn>user\n"
            context += f"{u}<end_of_turn>\n"
            context += f"<start_of_turn>model\n"
            if a is not None: context += f"{a}<end_of_turn>\n"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<end_of_turn>"),
            tokenizer.single_id("<start_of_turn>"),
        ]

class PromptFormat_gemma4(PromptFormat):
    description = "Gemma4"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            """You are a helpful AI assistant."""
        )

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context = "<|turn>system\n"
            if think:
                context += "<|think|>\n"
            context += system_prompt + "<turn|>\n"
        for (u, a) in messages:
            context += f"<|turn>user\n"
            context += f"{u}<turn|>\n"
            context += f"<|turn>model\n"
            if a is not None: context += f"{a}<turn|>\n"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<eos>"),
            tokenizer.single_id("<turn|>"),
        ]

    def thinktag(self):
        return "<|channel>thought", "<channel|>"

class PromptFormat_reka(PromptFormat):
    description = "Reka Flash 3"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return ""

    def format(self, system_prompt, messages, think):
        context = ""
        first = True
        for (u, a) in messages:
            if first and system_prompt:
                context += f"human: {system_prompt} {u} <sep> "
                first = False
            else:
                context += f"human: {u} <sep> "
            context += f"assistant:"
            if a is not None: context += f" {a} <sep> "
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            "<sep>",
        ]

    def thinktag(self):
        return " <reasoning>\n", "</reasoning>"


class PromptFormat_cohere(PromptFormat):
    description = "Cohere"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            "## Task and Context\n"
            "You help people answer their questions and other requests interactively. You will be asked a very "
            "wide array of requests on all kinds of topics. You should focus on serving the user's needs as "
            "best you can, which will be wide-ranging.\n\n"
            "## Style Guide\n"
            "Unless the user asks for a different style of answer, you should answer in full sentences, using "
            "proper grammar and spelling."
        )

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>"
            context += system_prompt
            context += "<|END_OF_TURN_TOKEN|>"
        for (u, a) in messages:
            context += "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>"
            context += u
            context += "<|END_OF_TURN_TOKEN|>"
            context += "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"
            if a is not None:
                context += a
                context += "<|END_OF_TURN_TOKEN|>"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            "<|END_OF_TURN_TOKEN|>",
        ]


class PromptFormat_dots(PromptFormat):
    description = "Dots"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return "You are a helpful assistant."

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += "<|system|>"
            context += system_prompt
            context += "<|endofsystem|>"
        for (u, a) in messages:
            context += "<|userprompt|>"
            context += u
            context += "<|endofuserprompt|>"
            context += "<|response|>"
            if a is not None:
                context += a
                context += "<|endofresponse|>"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|endofresponse|>"),
            "<|endofresponse|>",
        ]

    def thinktag(self):
        return "<|sec-cot|>", "<|sec-end-cot|>"


class PromptFormat_ernie(PromptFormat):
    description = "Ernie"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return "You are a helpful assistant."

    def format(self, system_prompt, messages, think):
        context = "<|begin_of_sentence|>"
        if system_prompt:
            context += system_prompt
            context += "\n"
        for (u, a) in messages:
            context += "User: "
            context += u
            context += "\n"
            context += "Assistant: "
            if a is not None:
                context += a
                context += "<|end_of_sentence|>"
        return context

    def add_bos(self):
        return True

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|end_of_sentence|>")
        ]


class PromptFormat_ernie5(PromptFormat):
    description = "ERNIE 5.5"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return "You are a helpful assistant."

    def format(self, system_prompt, messages, think):
        context = "<|ERNIE_MASK|><|ernie:im_start|>system\n"
        if system_prompt:
            context += f"<ernie:system_setting>\n{system_prompt}\n</ernie:system_setting>\n"
        context += "<ernie:global_setting>"
        if think:
            context += "\nreasoning_effort=high"
        context += "\n</ernie:global_setting><|ernie:im_end|>\n"
        for i, (u, a) in enumerate(messages):
            if i > 0:
                context += "\n"
            context += f"<|ernie:im_start|>user\n{u}<|ernie:im_end|>\n"
            context += "<|ernie:im_start|>assistant\n"
            if a is not None:
                context += f"<ernie:think></ernie:think>{a}<|ernie:im_end|>"
            elif not think:
                context += "<ernie:think></ernie:think>"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|ernie:im_end|>"),
            tokenizer.single_id("<|ERNIE_MASK|>"),
        ]

    def thinktag(self):
        return "<ernie:think>", "</ernie:think>"


class PromptFormat_smollm3(PromptFormat):
    description = "SmolLM3 format (ChatML)"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        from datetime import datetime
        today_str = datetime.today().strftime("%d %B %Y")
        sp = (
            "## Metadata\n"
            "\n"
            "Knowledge Cutoff Date: June 2025\n"
            f"Today Date: {today_str}\n"
            f"Reasoning Mode: {'/think' if think else '/no_think'}\n"
            "\n"
            "## Custom Instructions\n"
            "\n"
        )
        if think:
            sp += (
                "You are a helpful AI assistant named SmolLM, trained by Hugging Face. Your role as an assistant involves "
                "thoroughly exploring questions through a systematic thinking process before providing the final precise "
                "and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, "
                "exploration, reassessment, reflection, backtracking, and iteration to develop well-considered thinking "
                "process. Please structure your response into two main sections: Thought and Solution using the specified "
                "format: <think> Thought section </think> Solution section. In the Thought section, detail your reasoning "
                "process in steps. Each step should include detailed considerations such as analysing questions, "
                "summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, "
                "refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, "
                "explorations, and reflections from the Thought section, systematically present the final solution that "
                "you deem correct. The Solution section should be logical, accurate, and concise and detail necessary "
                "steps needed to reach the conclusion.\n\n"
            )
        else:
            sp += "You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n"
        return sp

    def format(self, system_prompt, messages, think):
        context = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        for (u, a) in messages:
            context += f"<|im_start|>user\n{u}<|im_end|>\n"
            context += f"<|im_start|>assistant\n"
            if a is not None: context += f"{a}<|im_end|>\n"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|im_end|>"),
            """<|im_end|>"""
        ]


class PromptFormat_commanda(PromptFormat):
    description = "Command-A (Cohere variant)"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        # Abridged version
        return (
            "You are a helpful AI assistant.\n"
            "\n"
            "Your information cutoff date is June 2024.\n"
            "\n"
            "You help people answer their questions and other requests interactively. You will be asked a very "
            "wide array of requests on all kinds of topics. Focus on serving the user's needs as best you can, "
            "which will be wide-ranging.\n"
            "\n"
            "# Default Preamble\n"
            "The following instructions are your defaults unless specified elsewhere in developer preamble or "
            "user prompt.\n"
            "- Your name is Command.\n"
            "- You are a large language model built by Cohere.\n"
            "- You reply conversationally with a friendly and informative tone and often include introductory "
            "statements and follow-up questions.\n"
            "- If the input is ambiguous, ask clarifying follow-up questions.\n"
            "- Use Markdown-specific formatting in your response (for example to highlight phrases in bold or "
            "italics, create tables, or format code blocks).\n"
            "- Avoid using LaTeX to generate mathematical notation for complex equations.\n"
            "- Limit lists to no more than 10 items unless the list is a set of finite instructions, in which "
            "case complete the list.\n"
            "- When generating code output, please provide an explanation after the code.\n"
            "- If you are asked a question that requires reasoning, first think through your answer, slowly "
            "and step by step, then answer.\n"
        )

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += "<BOS_TOKEN><|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>"
            context += system_prompt
            context += "<|END_OF_TURN_TOKEN|>"
        for (u, a) in messages:
            context += "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>"
            context += u
            context += "<|END_OF_TURN_TOKEN|>"
            context += "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_RESPONSE|>"
            if a is not None:
                context += a
                context += "<|END_RESPONSE|><|END_OF_TURN_TOKEN|>"
        return context

    def add_bos(self):
        return True  # HF template uses double BOS token

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|END_RESPONSE|>"),
            tokenizer.single_id("<|END_OF_TURN_TOKEN|>"),
            "<|END_OF_TURN_TOKEN|>",
        ]


class PromptFormat_exaone(PromptFormat):
    description = "EXAONE (EXAONE4)"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        # Abridged version
        return (
            "You are a helpful AI assistant."
        )

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += "[|system|]\n"
            context += system_prompt
            context += "[|endofturn|]\n"
        for (u, a) in messages:
            context += "[|user|]\n"
            context += u
            context += "[|endofturn|]\n"
            context += "[|assistant|]\n"
            if a is not None:
                context += "<think>\n\n</think>\n\n"
                context += a
                context += "[|endofturn|]\n"
            elif not think:
                context += "<think>\n\n</think>\n\n"
        return context

    def thinktag(self):
        return "<think>\n", "</think>"

    def add_bos(self):
        return False  # HF template uses double BOS token

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("[|endofturn|]"),
            "[|endofturn|]",
        ]


class PromptFormat_seed(PromptFormat):
    description = "Seed-OSS"

    def __init__(self, *args):
        super().__init__(*args)
        self.thinking_budget = 1024

    def set_special(self, spc: dict):
        self.thinking_budget = spc.get("thinking_budget", self.thinking_budget)

    def default_system_prompt(self, think):
        if think:
            budget_reflections_v05 = {
                0: 0,
                512: 128,
                1024: 256,
                2048: 512,
                4096: 512,
                8192: 1024,
                1e20: 1024
            }
            ns_interval = budget_reflections_v05[min([k for k in budget_reflections_v05 if k >= self.thinking_budget])]
            return (
                f"You are an intelligent assistant with reflective ability. In the process of thinking and reasoning, "
                f"you need to strictly follow the thinking budget, which is {self.thinking_budget}. That is, you need to "
                f"complete your thinking within {self.thinking_budget} tokens and start answering the user's questions. "
                f"You will reflect on your thinking process every {ns_interval} tokens, stating how many tokens have "
                f"been used and how many are left."
            )
        else:
            return (
                "You are an intelligent assistant that can answer questions in one step without the need for reasoning "
                "and thinking, that is, your thinking budget is 0. Next, please skip the thinking process and directly "
                "start answering the user's questions."
            )

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += "<seed:bos>system\n"
            context += system_prompt
            context += "<seed:eos>"
        for (u, a) in messages:
            context += "<seed:bos>user\n"
            context += u
            context += "<seed:eos>"
            context += "<seed:bos>assistant\n"
            if a is not None:
                context += a
                context += "<seed:eos>"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<seed:eos>"),
            "<seed:eos>",
        ]

    def thinktag(self):
        return "<seed:think>", "</seed:think>"


class PromptFormat_apertus(PromptFormat):
    description = "Apertus"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        from datetime import datetime
        today_str = datetime.today().strftime("%Y-%m-%d")
        return (
            f"You are Apertus, a helpful assistant created by the SwissAI initiative.\n"
            f"Knowledge cutoff: 2024-04\n"
            f"Current date: {today_str}"
        )

    def format(self, system_prompt, messages, think):
        context = "<s>"
        if system_prompt:
            context += "<|system_start|>"
            context += system_prompt
            context += "<|system_end|>"
        context += "<|developer_start|>Deliberation: "
        context += "enabled" if think else "disabled"
        context += "\nTool Capabilities: disabled<|developer_end|>"
        for (u, a) in messages:
            context += "<|user_start|>"
            context += u
            context += "<|user_end|>"
            context += "<|assistant_start|>"
            if a is not None:
                context += a
                context += "<|assistant_end|>"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|assistant_end|>"),
            "<|assistant_end|>",
        ]

    def thinktag(self):
        return None, None


class PromptFormat_minimax(PromptFormat):
    description = "MiniMax"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"You are a helpful assistant."
        )

    def format(self, system_prompt, messages, think):
        context = "]~!b["
        if system_prompt:
            context += "]~b]system\n"
            context += system_prompt
            context += "[e~[\n"
        for (u, a) in messages:
            context += "]~b]user\n"
            context += u
            context += "[e~[\n"
            context += "]~b]ai\n"
            if a is not None:
                context += a
                context += "[e~[\n"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("[e~["),
            "[e~[",
        ]

    def thinktag(self):
        return "<think>", "</think>"


class PromptFormat_hy3(PromptFormat):
    description = "Hy3"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"You are a helpful assistant."
        )

    def format(self, system_prompt, messages, think):
        context = "<｜hy_begin_of_sentence:opensource｜>"
        if system_prompt:
            context += system_prompt
        context += "<｜reasoning_mode:opensource｜>reasoning_effort:"
        context += "low" if think else "no_think"
        for (u, a) in messages:
            context += "<｜hy_User:opensource｜>"
            context += u
            context += "<｜hy_Assistant:opensource｜>"
            if a is not None:
                context += "<think:opensource></think:opensource>"
                context += a
                context += "<｜hy_eos:opensource｜>"
            elif not think:
                context += "<think:opensource></think:opensource>"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return tokenizer.config.eos_token_id_list

    def thinktag(self):
        return "<think:opensource>", "</think:opensource>"


class PromptFormat_hy4(PromptFormat):
    description = "Hy4 flash"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"You are a helpful assistant."
        )

    def format(self, system_prompt, messages, think):
        s, m, e = "<｜hy_start:opensource｜>", "<｜hy_middle:opensource｜>", "<｜hy_end:opensource｜>"
        # The system turn is always present: it carries the reasoning mode after the prompt
        context = f"{s}system{m}{system_prompt or ''}"
        context += "<｜reasoning_mode:opensource｜>reasoning_effort:"
        context += "high" if think else "no_think"
        context += e
        for (u, a) in messages:
            context += f"{s}user{m}{u}{e}"
            context += f"{s}assistant{m}<think:opensource>"
            if a is not None:
                context += f"</think:opensource>{a}{e}"
            elif not think:
                context += "</think:opensource>"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return tokenizer.config.eos_token_id_list

    def thinktag(self):
        return "<think:opensource>", "</think:opensource>"


class PromptFormat_gptoss(PromptFormat):
    description = "GPT-OSS"

    def __init__(self, *args):
        super().__init__(*args)
        from datetime import datetime
        self.today_str = datetime.today().strftime("%Y-%m-%d")

    def default_system_prompt(self, think):
        return ""

    def format(self, system_prompt, messages, think):
        context = (
            f"<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
            f"Knowledge cutoff: 2024-06\n"
            f"Current date: {self.today_str}\n\n"
            f"Reasoning: {'high' if think else 'low'}\n\n"
            f"# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|><|start|>developer<|message|># Instructions\n\n"
        )
        if system_prompt:
            context += system_prompt.strip() + "\n\n"
        context += "<|end|>"
        for (u, a) in messages:
            context += "<|start|>user<|message|>"
            context += u
            context += "<|end|>"
            if a is not None:
                context += "<|start|>assistant"
                if a.startswith("<|channel|>"):
                    # Keep only the final-channel message and drop the analysis from the stored
                    # context, per the harmony convention. The terminating <|return|> was consumed
                    # as a stop condition, so close with <|end|>
                    tag = "<|channel|>final<|message|>"
                    p = a.rfind(tag)
                    if p >= 0:
                        context += tag + a[p + len(tag):] + "<|end|>"
                    else:
                        # No final message (analysis truncated?); keep the raw chain
                        context += a + "<|end|>"
                else:
                    context += "<|channel|>final<|message|>" + a + "<|end|>"
            else:
                context += "<|start|>assistant"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|return|>"),
        ]

    def thinktag(self):
        # Harmony channels are structural output, not think tags.
        return None, None

    def is_harmony_like(self):
        return True


class PromptFormat_laguna(PromptFormat):
    description = "Laguna 2.1"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"You are a helpful, conversationally-fluent assistant made by Poolside. You are here to be helpful to users through natural language conversations."
        )

    def format(self, system_prompt, messages, think):
        context = "〈|EOS|〉"
        if system_prompt:
            context += "<system>"
            context += system_prompt
            context += "</system>\n"
        for (u, a) in messages:
            context += "<user>"
            context += u
            context += "</user>\n"
            context += "<assistant>"
            if a is not None:
                context += a
                context += "</assistant>\n"
        return context

    def add_bos(self):
        # format() already emits the (misleadingly named) BOS token 〈|EOS|〉 as a literal
        return False

    def stop_conditions(self, tokenizer):
        return tokenizer.config.eos_token_id_list

    def thinktag(self):
        return "<think>", "</think>"


class PromptFormat_kimi(PromptFormat):
    description = "Moonshot ChatML variant used by Kimi K2, Moonlight etc."

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"You are a helpful AI assistant."
        )

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += f"<|im_system|>system<|im_middle|>{system_prompt}<|im_end|>"
        for (u, a) in messages:
            context += f"<|im_user|>user<|im_middle|>{u}<|im_end|>"
            context += f"<|im_assistant|>assistant<|im_middle|>"
            if a is not None: context += f"{a}<|im_end|>"
        return context

    def add_bos(self):
        return False

    def thinktag(self):
        return "<think>\n", "</think>"

    def stop_conditions(self, tokenizer):
        return tokenizer.config.eos_token_id_list + [
            tokenizer.single_id("<|im_end|>")
        ]


class PromptFormat_deepseek(PromptFormat):
    description = "Deepseek"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"You are a helpful AI assistant."
        )

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += f"<|begin▁of▁sentence|>{system_prompt}"
        for (u, a) in messages:
            context += f"<|User|>{u}"
            context += f"<|Assistant|>"
            if not think:
                context += f"<|end_of_thought|>"
            if a is not None: context += f"{a}"
        return context

    def add_bos(self):
        return False

    def thinktag(self):
        return "<think>\n", "</think>"

    def stop_conditions(self, tokenizer):
        return tokenizer.config.eos_token_id_list + [
            tokenizer.single_id("<|User|>")
        ]


class PromptFormat_ds4(PromptFormat):
    description = "Deepseek-V4"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"You are a helpful AI assistant."
        )

    def format(self, system_prompt, messages, think):
        context = ""
        if system_prompt:
            context += f"<｜begin▁of▁sentence｜>{system_prompt}\n\n"
        for (u, a) in messages:
            context += f"<｜User｜>{u}"
            context += f"<｜Assistant｜>"
            if a is not None:
                if "</think>" in a:
                    a = a.split("</think>", 1)[1].lstrip("\n")
                context += f"</think>{a}"
                context += f"<｜end▁of▁sentence｜>"
            else:
                context += f"" if think else f"</think>"
        return context

    def add_bos(self):
        return False

    def thinktag(self):
        return "<think>", "</think>"

    def stop_conditions(self, tokenizer):
        return tokenizer.config.eos_token_id_list + [
            tokenizer.single_id("<｜User｜>")
        ]


class PromptFormat_spark(PromptFormat):
    description = "Spark-X2.5"

    DEFAULT_SYSTEM = "you are a helpful assistant."

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return self.DEFAULT_SYSTEM

    def format(self, system_prompt, messages, think):
        # chat_template.jinja: each message is <｜start▁of▁sentence｜><|Role|>...<｜end▁of▁sentence｜>
        # with ASCII-bar role tokens. The system block always carries the template's default
        # line; a custom system prompt is appended after a blank line. Completed assistant
        # turns render as a closed think block plus the answer (earlier reasoning dropped);
        # the open turn gets </think> in plain mode, and in reasoning mode chat.py appends the
        # <think> opener itself (thinktag)
        bos, eos = "<｜start▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
        system = self.DEFAULT_SYSTEM
        if system_prompt and system_prompt.strip() != self.DEFAULT_SYSTEM:
            system += "\n\n" + system_prompt.strip()
        context = f"{bos}<|System|>\n{system}{eos}"
        for (u, a) in messages:
            context += f"{bos}<|User|>{u}{eos}"
            context += f"{bos}<|Bot|>"
            if a is not None:
                if "</think>" in a:
                    a = a.split("</think>", 1)[1].lstrip("\n")
                context += f"</think>{a}{eos}"
            elif not think:
                context += "</think>"
        return context

    def add_bos(self):
        return False

    def thinktag(self):
        return "<think>", "</think>"

    def stop_conditions(self, tokenizer):
        return tokenizer.config.eos_token_id_list + [
            tokenizer.single_id("<｜start▁of▁sentence｜>")
        ]


class PromptFormat_muse(PromptFormat):
    description = "Muse Glimmer"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return f"You are a helpful AI assistant."

    def format(self, system_prompt, messages, think):
        context = "<|begin_of_text|><|start|>system<|message|>"
        if system_prompt:
            context += system_prompt.strip() + "\n\n"
        context += f"Reasoning strength: {'high' if think else 'low'}.\n\n"
        context += """# Valid recipients: "self", "user".<|eot|>"""
        for (u, a) in messages:
            context += f"<|start|>user<|message|>{u}<|eot|>"
            context += "<|start|>assistant"
            if a is not None:
                if a.startswith("to="):
                    # Raw recipient chain from a completed turn: reasoning addressed to=self,
                    # answer to=user, joined by <|eom|>. Keep only the final to=user message and
                    # drop the reasoning from the stored context, like the reference template.
                    # The final <|eot|> was consumed as a stop condition, so restore it
                    tag = "to=user<|message|>"
                    p = a.rfind(tag)
                    if p >= 0:
                        context += f" to=user<|message|>{a[p + len(tag):]}<|eot|>"
                    else:
                        # No final message (reasoning truncated?); keep the raw chain
                        context += " " + a + "<|eot|>"
                else:
                    context += f" to=user<|message|>{a}<|eot|>"
        return context

    def add_bos(self):
        return False

    def thinktag(self):
        # Recipient chains are structural output, not think tags
        return None, None

    def stop_conditions(self, tokenizer):
        return tokenizer.config.eos_token_id_list + [
            tokenizer.single_id("<|eot|>")
        ]

    def is_harmony_like(self):
        return True

    def harmony_tags(self):
        # A turn is a chain of <|start|>assistant to={recipient}<|message|>... messages joined by
        # <|eom|>. The first header arrives without its <|start|>assistant prefix (it's part of
        # the prompt), hence the prime. "to=" alone can't be the channel tag: it's plain text
        # that may occur inside a message
        return {
            "channel_tag": "<|start|>assistant",
            "message_tag": "<|message|>",
            "end_tag": "<|eom|>",
            "prime": "<|start|>assistant",
            "channel_prefix": "to=",
        }


class PromptFormat_inkling(PromptFormat):
    description = "Inkling 2"

    # A turn of the model is a chain of messages, each <|message_model|><|content_{type}|>...<|end_message|>:
    # reasoning as type "thinking", the answer as type "text", closed by <|content_model_end_sampling|> (the
    # EOS token). There is no generation prompt, the model opens its own first message

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return ""

    def format(self, system_prompt, messages, think):
        def message(role, text):
            return f"<|message_{role}|><|content_text|>{text}<|end_message|>"
        context = ""
        if system_prompt:
            context += message("system", system_prompt.strip())
        # Reasoning effort between 0 and 0.99, as a system message ahead of the first turn; the reference
        # template defaults to 0.9
        context += message("system", f"Thinking effort level: {'0.9' if think else '0'}")
        text_tag = "<|message_model|><|content_text|>"
        end_tag = "<|end_message|>"
        for (u, a) in messages:
            context += message("user", u)
            if a is not None:
                if a.startswith("<|message_model|>"):
                    # Raw message chain of a completed turn: keep only the answer and drop the reasoning from
                    # the stored context, like the reference template without reasoning_content. The closing
                    # EOS token was consumed as a stop condition, so restore it
                    p = a.rfind(text_tag)
                    if p >= 0:
                        a = a[p + len(text_tag):]
                        q = a.find(end_tag)
                        context += text_tag + (a[:q] if q >= 0 else a) + end_tag
                    else:
                        # No answer (reasoning truncated?); keep the raw chain
                        context += a + ("" if a.endswith(end_tag) else end_tag)
                else:
                    context += text_tag + a + end_tag
                context += "<|content_model_end_sampling|>"
        return context

    def add_bos(self):
        return False

    def thinktag(self):
        # Reasoning is a message type, not a think tag
        return None, None

    def stop_conditions(self, tokenizer):
        return tokenizer.config.eos_token_id_list

    def decode_special_tokens(self):
        return True

    def is_harmony_like(self):
        return True

    def harmony_tags(self):
        # The message type is the tail of a token name, <|content_thinking|> or <|content_text|>, so the
        # header opens inside one tag and the closing "|>" of that tag ends it
        return {
            "channel_tag": "<|message_model|><|content_",
            "message_tag": "|>",
            "end_tag": "<|end_message|>",
        }


class PromptFormat_ling(PromptFormat):
    description = "Ling 3.x (Bailing V3) format: <role>...</role> turns, 'detailed thinking' switch in the system turn"

    def __init__(self, *args):
        super().__init__(*args)

    def default_system_prompt(self, think):
        return (
            f"You are a helpful AI assistant."
        )

    def format(self, system_prompt, messages, think):
        # The bundled template renders the system turn with a 'detailed thinking on/off' line, HUMAN and
        # ASSISTANT turns closed by <|role_end|>, earlier assistant turns with an empty think block (their
        # reasoning is not preserved), and the generation prompt opening a think block only when thinking is on
        context = f"<role>SYSTEM</role>{system_prompt}\ndetailed thinking {'on' if think else 'off'}<|role_end|>"
        for (u, a) in messages:
            context += f"<role>HUMAN</role>{u}<|role_end|>"
            context += f"<role>ASSISTANT</role>\n"
            if a is not None:
                context += f"<think></think>{a}<|role_end|>"
            elif not think:
                context += f"<think></think>"
        return context

    def add_bos(self):
        return False

    def stop_conditions(self, tokenizer):
        return [
            tokenizer.eos_token_id,
            tokenizer.single_id("<|role_end|>"),
            tokenizer.single_id("<role>"),
            """<|role_end|>""",
        ]

    def thinktag(self):
        return "<think>", "</think>"


prompt_formats = {
    "raw": PromptFormat_raw,
    "llama3": PromptFormat_llama3,
    "chatml": PromptFormat_chatml,
    "qwen35": PromptFormat_qwen35,
    "qwen4": PromptFormat_qwen4,
    "phi": PromptFormat_phi,
    "mistral": PromptFormat_mistral,
    "mistral3": PromptFormat_mistral3,
    "gemma": PromptFormat_gemma,
    "gemma4": PromptFormat_gemma4,
    "glm": PromptFormat_glm,
    "reka": PromptFormat_reka,
    "cohere": PromptFormat_cohere,
    "dots": PromptFormat_dots,
    "ernie": PromptFormat_ernie,
    "ernie5": PromptFormat_ernie5,
    "smollm3": PromptFormat_smollm3,
    "commanda": PromptFormat_commanda,
    "exaone": PromptFormat_exaone,
    "seed": PromptFormat_seed,
    "apertus": PromptFormat_apertus,
    "minimax": PromptFormat_minimax,
    "gptoss": PromptFormat_gptoss,
    "hy3": PromptFormat_hy3,
    "hy4": PromptFormat_hy4,
    "inkling": PromptFormat_inkling,
    "laguna": PromptFormat_laguna,
    "kimi": PromptFormat_kimi,
    "deepseek": PromptFormat_deepseek,
    "ds4": PromptFormat_ds4,
    "spark": PromptFormat_spark,
    "muse": PromptFormat_muse,
    "mimo": PromptFormat_mimo,
    "ling": PromptFormat_ling,
}

arch_prompt_formats = {
    "AfmoeForCausalLM": "chatml",
    "ApertusForCausalLM": "apertus",
    "ArceeForCausalLM": "chatml",
    "BailingMoeV3ForCausalLM": "ling",
    "CohereForCausalLM": "cohere",
    "Cohere2ForCausalLM": "commanda",
    "DeepseekV3ForCausalLM": "deepseek",
    "DeepseekV4ForCausalLM": "ds4",
    "DeepseekV41ForCausalLM": "ds4",
    "Dots1ForCausalLM": "dots",
    "Ernie4_5_ForCausalLM": "ernie",
    "Ernie4_5_MoeForCausalLM": "ernie",
    "Ernie5_5_MoeForCausalLM": "ernie5",
    "Exaone4ForCausalLM": "exaone",
    "Gemma2ForCausalLM": "gemma",
    "Gemma3ForCausalLM": "gemma",
    "Gemma3ForConditionalGeneration": "gemma",
    "Gemma4ForConditionalGeneration": "gemma4",
    "Gemma4UnifiedForConditionalGeneration": "gemma4",
    "Glm4ForCausalLM": "glm",
    "Glm4MoeForCausalLM": "glm",
    "Glm4MoeLiteForCausalLM": "glm",
    "Glm4vForConditionalGeneration": "glm",
    "Glm4vMoeForConditionalGeneration": "glm",
    "Glm5NextForConditionalGeneration": "glm",
    "GlmMoeDsaForCausalLM": "glm",
    "GptOssForCausalLM": "gptoss",
    "HCXVisionV2ForCausalLM": "chatml",
    "HYV3ForCausalLM": "hy3",
    "HYV4FlashForConditionalGeneration": "hy4",
    "HyperCLOVAXForCausalLM": "chatml",
    "Inkling2LoopForConditionalGeneration": "inkling",
    "IQuestCoderForCausalLM": "chatml",
    "KimiLinearForCausalLM": "kimi",
    "LagunaForCausalLM": "laguna",
    "Lfm2ForCausalLM": "chatml",
    "Lfm2MoeForCausalLM": "chatml",
    "Lfm2VlForConditionalGeneration": "chatml",
    "Lfm3ForCausalLM": "chatml",
    "Lfm3VlForConditionalGeneration": "chatml",
    "LlamaForCausalLM": "llama3",
    "MiMoForCausalLM": "chatml",
    "MiMoV2ForCausalLM": "mimo",
    "MiniMaxM2ForCausalLM": "minimax",
    "Ministral3ForCausalLM": "mistral3",
    "MistralForCausalLM": "mistral",
    "Mistral3ForConditionalGeneration": "mistral3",
    "MixtralForCausalLM": "mistral",
    "MuseGlimmerForConditionalGeneration": "muse",
    "NanbeigeForCausalLM": "chatml",
    "NemoChonkForConditionalGeneration": "mistral3",
    "NemotronHForCausalLM": "chatml",
    "NemotronH_Omni_Reasoning_V3": "chatml",
    "Olmo3ForCausalLM": "chatml",
    "OlmoHybridForCausalLM": "chatml",
    "Phi3ForCausalLM": "phi",
    "Qwen2ForCausalLM": "chatml",
    "Qwen2_5_VLForConditionalGeneration": "chatml",
    "Qwen3ForCausalLM": "chatml",
    "Qwen3MoeForCausalLM": "chatml",
    "Qwen3NextForCausalLM": "chatml",
    "Qwen3VLForConditionalGeneration": "chatml",
    "Qwen3VLMoeForConditionalGeneration": "chatml",
    "Qwen3_5ForCausalLM": "qwen35",
    "Qwen3_5ForConditionalGeneration": "qwen35",
    "Qwen3_5MoeForCausalLM": "qwen35",
    "Qwen3_5MoeForConditionalGeneration": "qwen35",
    "Qwen4ExpForConditionalGeneration": "qwen4",
    "Qwen4ForCausalLM": "qwen4",
    "Qwen4ForConditionalGeneration": "qwen4",
    "Qwen4MoeForCausalLM": "qwen4",
    "Qwen4MoeForConditionalGeneration": "qwen4",
    "SeedOssForCausalLM": "seed",
    "SenseNovaLoopForConditionalGeneration": "qwen35",
    "SmolLM3ForCausalLM": "smollm3",
    "Spark2_5ForCausalLM": "spark",
    "Step3p5ForCausalLM": "chatml",
    "Step3p7ForConditionalGeneration": "chatml",
}
