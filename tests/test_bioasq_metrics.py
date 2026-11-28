from publens_ws3.eval.bioasq_metrics import (expert_items, factoid_scores, list_scores,
                                             normalize_answer, question_metrics, rouge_scores,
                                             run_metrics, yesno_macro_f1)


def test_normalization_and_expert_items():
    assert normalize_answer("The c-Met!") == "c met"
    assert expert_items(["Oxytocin", "OXT"]) == [["oxytocin", "oxt"]]
    assert expert_items([["Hedgehog", "Hh"], ["Notch"]]) == [["hedgehog", "hh"], ["notch"]]


def test_factoid_strict_lenient_mrr():
    assert factoid_scores(["Semagacestat"], ["semagacestat"]) == {"strict": True, "lenient": True, "rr": 1.0}
    s = factoid_scores(["aspirin", "semagacestat"], [["Semagacestat"]])
    assert s["strict"] is False and s["lenient"] is True and s["rr"] == 0.5
    assert factoid_scores([], ["x"])["rr"] == 0.0


def test_list_precision_recall_f1():
    s = list_scores(["Hedgehog", "Notch", "Ras"], [["Hedgehog", "Hh"], ["Notch"], ["Wnt"], ["Myc"]])
    assert round(s["precision"], 3) == 0.667 and s["recall"] == 0.5
    assert round(s["f1"], 3) == 0.571
    assert list_scores([], [["a"]])["f1"] == 0.0


def test_yesno_macro_f1():
    assert yesno_macro_f1([("yes", "yes"), ("no", "no")]) == 1.0
    assert yesno_macro_f1([("yes", "no"), ("no", "yes")]) == 0.0
    assert yesno_macro_f1([("unclear", "yes"), ("yes", "yes")]) == 2 / 3


def test_rouge():
    same = rouge_scores("metformin lowers colorectal cancer risk", "metformin lowers colorectal cancer risk")
    assert same["rouge2_f1"] == 1.0 and same["rougesu4_f1"] == 1.0
    none = rouge_scores("aspirin helps", "metformin lowers risk")
    assert none["rouge2_f1"] == 0.0


def test_question_and_run_metrics():
    rows = [question_metrics("yesno", "yes", "yes", "Yes, it does.", "Yes."),
            question_metrics("factoid", ["oxytocin"], ["Oxytocin"], "Oxytocin.", "Oxytocin."),
            question_metrics("list", ["a", "b"], [["a"], ["c"]], "A and B.", "A and C."),
            question_metrics("summary", None, None, "Some text.", "Some text.")]
    m = run_metrics(rows)
    assert m["yesno_accuracy"] == 1.0 and m["factoid_strict_acc"] == 1.0
    assert m["list_f1"] == 0.5 and m["ideal_n"] == 4


def test_relaxed_matching():
    from publens_ws3.eval.bioasq_metrics import relaxed_match
    n = normalize_answer
    assert relaxed_match(n("LAMP-2A"), n("LAMP2A"))
    assert relaxed_match(n("February 2020"), n("In February 2020"))
    assert relaxed_match(n("Plasmodium"), n("Plasmodium species"))
    assert not relaxed_match(n("acquired"), n("both inherited and acquired"))   # covers < half
    assert factoid_scores(["February 2020"], ["In February 2020"], relaxed=True)["strict"]
    assert not factoid_scores(["February 2020"], ["In February 2020"])["strict"]
