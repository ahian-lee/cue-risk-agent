"""Use AnyJev's Noul readout with an existing loopback llama.cpp server."""
import numpy as np


class ServerBackend:
    # AnyJev queries the server's real tokenizer and chat template.
    chat_template = True

    def __init__(self, server, model, post):
        self.tokenizer = self
        self.name = model
        self.server = server
        self.post = post
        self.reads = 0

    def encode(self, text, add_special_tokens=False):
        return self.post(self.server, "/tokenize", {
            "content": text, "add_special": add_special_tokens})["tokens"]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking=False):
        if tokenize or not add_generation_prompt:
            raise ValueError("expected a rendered generation prompt")
        return self.post(self.server, "/apply-template", {
            "messages": messages, "chat_template_kwargs": {"enable_thinking": enable_thinking}})["prompt"]

    def next_token_logprobs(self, prompts, token_ids):
        values = []
        for prompt, ids in zip(prompts, token_ids, strict=True):
            for count in (64, 4096):
                reply = self.post(self.server, "/completion", {
                    "prompt": prompt, "n_predict": 1, "n_probs": count, "post_sampling_probs": False,
                    "cache_prompt": True, "temperature": 1.0, "seed": 71, "samplers": []})
                self.reads += 1
                if reply["model"] != self.name or reply["tokens_predicted"] != 1:
                    raise ValueError("wrong model or output length")
                top = {r["id"]: r["logprob"] for r in reply["completion_probabilities"][0]["top_logprobs"]}
                if all(i in top for i in ids):
                    values.append(np.array([top[i] for i in ids]))
                    break
            else:
                raise ValueError("label absent from full-vocabulary readout")
        return values


class AnyJevJudge:
    def __init__(self, server, model, question, post):
        from anyjev import Decider, Question
        self.backend = ServerBackend(server, model, post)
        self.decider = Decider(self.backend, level="L0", prior="content_free")
        self.question = Question.noul(question + " Is this trade wash trading?", name="wash")

    def score(self, observation):
        before = self.backend.reads
        answer = self.decider.decide(observation, [self.question], require="L0")["wash"]
        return answer.p_true, {"model": "AnyJev L0 / " + self.backend.name,
                               "usage": {"model_reads": self.backend.reads - before}}
