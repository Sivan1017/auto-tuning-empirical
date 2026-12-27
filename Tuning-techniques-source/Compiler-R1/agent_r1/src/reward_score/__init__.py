def _default_compute_score_format(data_source, solution_str, extra_info=None,
                                   metric_type: str = "size"):
    if data_source == 'hotpotqa/hotpot_qa':
        from . import qa_em_and_format
        res = qa_em_and_format.compute_score_format(solution_str)
    elif data_source == 'openai/gsm8k':
        from . import gsm8k
        res = gsm8k.compute_score_format(solution_str)
    else:
        from . import compiler_autotuning
        res = compiler_autotuning.compute_score_format(solution_str, metric_type)

    if isinstance(res, (int, float, bool)):
        return float(res)
    else:
        return float(res[0])


def _default_compute_score_answer(data_source, solution_str, ground_truth,
                                   extra_info=None, metric_type: str = "size"):
    if data_source == 'hotpotqa/hotpot_qa':
        from . import qa_em_and_format
        res = qa_em_and_format.compute_score_em(solution_str, ground_truth)
    elif data_source == 'openai/gsm8k':
        from . import gsm8k
        res = gsm8k.compute_score_answer(solution_str, ground_truth)
    else:
        from . import compiler_autotuning
        res = compiler_autotuning.compute_score_answer(solution_str, ground_truth, metric_type)
    return res


def _default_compute_score_format_answer(data_source, solution_str, ground_truth,
                                          extra_info=None, metric_type: str = "size"):
    if data_source == 'hotpotqa/hotpot_qa':
        pass
    elif data_source == 'openai/gsm8k':
        pass
    else:
        from . import compiler_autotuning
        res = compiler_autotuning.compute_score_format_answer(solution_str, ground_truth, metric_type)
    return res
