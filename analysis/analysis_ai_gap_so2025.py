from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "data_outputs"

PUBLIC_CSV = DATA_DIR / "survey_results_public.csv"
SCHEMA_CSV = DATA_DIR / "survey_results_schema.csv"

LIKERT_COLUMNS = {
    "AIAgentImpactStrongly disagree": 1,
    "AIAgentImpactSomewhat disagree": 2,
    "AIAgentImpactNeutral": 3,
    "AIAgentImpactSomewhat agree": 4,
    "AIAgentImpactStrongly agree": 5,
}

STATEMENTS = {
    "impact_productivity": "AI agents have increased my productivity.",
    "impact_time_reduction": "AI agents have reduced the time spent on specific development tasks.",
    "impact_automation": "AI agents have helped me automate repetitive tasks.",
    "impact_collaboration": "AI agents have improved collaboration within my team.",
    "impact_quality": "AI agents have improved the quality of my code.",
    "impact_learning": "AI agents have accelerated my learning about new technologies or codebases.",
    "impact_complex_problem": "AI agents have helped me solve complex problems more effectively.",
}

TRUST_SCORE = {
    "Highly distrust": 1,
    "Somewhat distrust": 2,
    "Neither trust nor distrust": 3,
    "Somewhat trust": 4,
    "Highly trust": 5,
}

ORG_SIZE_SCORE = {
    "Just me - I am a freelancer, sole proprietor, etc.": 1,
    "Less than 20 employees": 2,
    "20 to 99 employees": 3,
    "100 to 499 employees": 4,
    "500 to 999 employees": 5,
    "1,000 to 4,999 employees": 6,
    "5,000 to 9,999 employees": 7,
    "10,000 or more employees": 8,
}

SO_FRICTION_SCORE = {
    "Rarely, almost never": 1,
    "Less than half of the time": 2,
    "About half of the time": 3,
    "More than half the time": 4,
}

ANALYSIS_COLUMNS = [
    "ResponseId",
    "MainBranch",
    "WorkExp",
    "DevType",
    "ICorPM",
    "OrgSize",
    "RemoteWork",
    "Industry",
    "ToolCountWork",
    "PlatformHaveWorkedWith",
    "OfficeStackAsyncHaveWorkedWith",
    "AISelect",
    "AIAcc",
    "AIFrustration",
    "SOFriction",
    "AIAgents",
    "AIAgent_Uses",
    "AIAgentObserveSecure",
    "AIToolCurrently partially AI",
    "AIToolCurrently mostly AI",
    *LIKERT_COLUMNS.keys(),
]


def normal_p_value(z: float) -> float:
    if not np.isfinite(z):
        return np.nan
    return math.erfc(abs(z) / math.sqrt(2.0))


def parse_likert_matrix(df: pd.DataFrame) -> pd.DataFrame:
    parsed = pd.DataFrame(index=df.index)
    for new_col, statement in STATEMENTS.items():
        values = pd.Series(np.nan, index=df.index, dtype="float64")
        for source_col, score in LIKERT_COLUMNS.items():
            mask = df[source_col].astype("string").str.contains(statement, regex=False, na=False)
            values.loc[mask] = score
        parsed[new_col] = values
    return parsed


def pct(series: pd.Series, condition) -> float:
    usable = series.dropna()
    if usable.empty:
        return np.nan
    return float(condition(usable).mean() * 100)


def count_selected(series: pd.Series) -> pd.Series:
    text = series.astype("string")
    missing = text.isna()
    counts = text.fillna("").map(lambda value: 0 if value == "" else len(value.split(";")))
    counts = counts.astype(float)
    counts.loc[missing] = np.nan
    return counts


def contains_any(series: pd.Series, terms: list[str]) -> pd.Series:
    text = series.astype("string")
    out = pd.Series(False, index=series.index)
    for term in terms:
        out = out | text.str.contains(term, regex=False, na=False)
    return out.astype(float)


def describe_likert(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        s = df[col].dropna()
        rows.append(
            {
                "variable": col,
                "statement": STATEMENTS.get(col, col),
                "n": int(s.shape[0]),
                "mean_1_to_5": s.mean(),
                "sd": s.std(ddof=1),
                "agree_pct": pct(s, lambda x: x >= 4),
                "strong_agree_pct": pct(s, lambda x: x == 5),
                "neutral_pct": pct(s, lambda x: x == 3),
                "disagree_pct": pct(s, lambda x: x <= 2),
                "strong_disagree_pct": pct(s, lambda x: x == 1),
            }
        )
    return pd.DataFrame(rows)


def paired_difference(df: pd.DataFrame, left: str, right: str) -> dict:
    pair = df[[left, right]].dropna()
    diff = pair[left] - pair[right]
    sd_diff = diff.std(ddof=1)
    se = diff.std(ddof=1) / math.sqrt(len(diff))
    z = diff.mean() / se
    return {
        "comparison": f"{left} minus {right}",
        "n": int(len(diff)),
        "left_mean": pair[left].mean(),
        "right_mean": pair[right].mean(),
        "mean_difference": diff.mean(),
        "sd_difference": sd_diff,
        "cohens_dz": diff.mean() / sd_diff,
        "z_approx": z,
        "p_approx": normal_p_value(z),
    }


def ols_hc1(df: pd.DataFrame, y_col: str, x_cols: list[str], model_name: str) -> pd.DataFrame:
    model_df = df[[y_col, *x_cols]].replace([np.inf, -np.inf], np.nan).dropna()
    y = model_df[y_col].to_numpy(dtype=float)
    x = model_df[x_cols].to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(x)), x])
    names = ["const", *x_cols]

    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    n, k = x.shape
    xtx_inv = np.linalg.pinv(x.T @ x)
    meat = x.T @ (x * (resid[:, None] ** 2))
    cov = (n / max(n - k, 1)) * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(cov))
    z = beta / se
    y_mean = y.mean()
    ss_total = ((y - y_mean) ** 2).sum()
    ss_resid = (resid**2).sum()
    r2 = np.nan if ss_total == 0 else 1 - ss_resid / ss_total

    return pd.DataFrame(
        {
            "model": model_name,
            "outcome": y_col,
            "term": names,
            "coef": beta,
            "robust_se": se,
            "z_approx": z,
            "p_approx": [normal_p_value(v) for v in z],
            "n": n,
            "r2": r2,
        }
    )


def logistic_mle(df: pd.DataFrame, y_col: str, x_cols: list[str], model_name: str) -> pd.DataFrame:
    model_df = df[[y_col, *x_cols]].replace([np.inf, -np.inf], np.nan).dropna()
    y = model_df[y_col].to_numpy(dtype=float)
    x = model_df[x_cols].to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(x)), x])
    names = ["const", *x_cols]

    beta = np.zeros(x.shape[1])
    y_mean = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    beta[0] = math.log(y_mean / (1 - y_mean))
    for _ in range(100):
        eta = np.clip(x @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        w = np.clip(p * (1 - p), 1e-6, None)
        z_work = eta + (y - p) / w
        xtwx = x.T @ (x * w[:, None])
        beta_new = np.linalg.pinv(xtwx) @ (x.T @ (w * z_work))
        if np.max(np.abs(beta_new - beta)) < 1e-8:
            beta = beta_new
            break
        beta = beta_new

    eta = np.clip(x @ beta, -30, 30)
    p = 1 / (1 + np.exp(-eta))
    w = np.clip(p * (1 - p), 1e-6, None)
    cov = np.linalg.pinv(x.T @ (x * w[:, None]))
    se = np.sqrt(np.diag(cov))
    z = beta / se
    ll_model = np.sum(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
    ll_null = np.sum(
        y * np.log(y_mean) + (1 - y) * np.log(1 - y_mean)
    )
    pseudo_r2 = np.nan if ll_null == 0 else 1 - ll_model / ll_null

    return pd.DataFrame(
        {
            "model": model_name,
            "outcome": y_col,
            "term": names,
            "coef_logit": beta,
            "odds_ratio": np.exp(beta),
            "se": se,
            "z_approx": z,
            "p_approx": [normal_p_value(v) for v in z],
            "n": len(y),
            "pseudo_r2_mcfadden": pseudo_r2,
        }
    )


def build_group_comparisons(df: pd.DataFrame) -> pd.DataFrame:
    specs = [
        ("tool_6plus", "Uses 6+ work tools"),
        ("platform_6plus", "Uses 6+ cloud/container/build/IaC tools"),
        ("collab_doc_3plus", "Uses 3+ collaboration/documentation tools"),
        ("cloud_container_iac", "Uses cloud/container/IaC tooling"),
        ("remote_or_flexible", "Remote, hybrid, or flexible work"),
        ("high_trust", "Somewhat/highly trusts AI output"),
        ("ai_testing_review_deploy", "Uses AI for testing/review/deploy work"),
        ("agent_observe_secure", "Uses AI-agent observability/security tools"),
        ("frustr_almost_right", "Reports almost-right AI solutions"),
        ("frustr_debugging", "Reports debugging AI code is time-consuming"),
        ("manager", "People manager"),
        ("professional_dev", "Professional developer"),
        ("devops_role", "DevOps engineer/professional role"),
        ("agent_daily", "Uses AI agents daily"),
    ]
    rows = []
    for col, label in specs:
        sub = df[[col, "productivity_score", "impact_collaboration", "gap_score", "wide_gap"]].dropna()
        if sub.empty:
            continue
        for value, value_label in [(1, "yes"), (0, "no")]:
            g = sub[sub[col] == value]
            if g.empty:
                continue
            rows.append(
                {
                    "group_variable": col,
                    "group_label": label,
                    "group_value": value_label,
                    "n": int(len(g)),
                    "productivity_mean": g["productivity_score"].mean(),
                    "collaboration_mean": g["impact_collaboration"].mean(),
                    "gap_mean": g["gap_score"].mean(),
                    "wide_gap_pct": g["wide_gap"].mean() * 100,
                }
            )
    return pd.DataFrame(rows)


def add_predictors(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["tool_count"] = pd.to_numeric(out["ToolCountWork"], errors="coerce")
    out["tool_count_capped"] = out["tool_count"].clip(lower=0, upper=30)
    out["tool_6plus"] = (out["tool_count"] >= 6).astype(float)
    out.loc[out["tool_count"].isna(), "tool_6plus"] = np.nan

    out["ai_trust_score"] = out["AIAcc"].map(TRUST_SCORE).astype(float)
    out["high_trust"] = (out["ai_trust_score"] >= 4).astype(float)
    out.loc[out["ai_trust_score"].isna(), "high_trust"] = np.nan

    out["org_size_score"] = out["OrgSize"].map(ORG_SIZE_SCORE).astype(float)
    out["remote_or_flexible"] = contains_any(
        out["RemoteWork"],
        ["Remote", "Hybrid", "Your choice"],
    )
    out.loc[out["RemoteWork"].isna(), "remote_or_flexible"] = np.nan

    out["platform_tool_count"] = count_selected(out["PlatformHaveWorkedWith"]).clip(lower=0, upper=20)
    out["collab_doc_tool_count"] = count_selected(out["OfficeStackAsyncHaveWorkedWith"]).clip(lower=0, upper=20)
    out["platform_6plus"] = (out["platform_tool_count"] >= 6).astype(float)
    out.loc[out["platform_tool_count"].isna(), "platform_6plus"] = np.nan
    out["collab_doc_3plus"] = (out["collab_doc_tool_count"] >= 3).astype(float)
    out.loc[out["collab_doc_tool_count"].isna(), "collab_doc_3plus"] = np.nan
    out["cloud_container_iac"] = contains_any(
        out["PlatformHaveWorkedWith"],
        [
            "Amazon Web Services",
            "Microsoft Azure",
            "Google Cloud",
            "Docker",
            "Kubernetes",
            "Terraform",
            "Ansible",
            "Pulumi",
            "Cloudflare",
        ],
    )
    out.loc[out["PlatformHaveWorkedWith"].isna(), "cloud_container_iac"] = np.nan

    out["so_ai_friction_score"] = out["SOFriction"].map(SO_FRICTION_SCORE).astype(float)
    out["agent_observe_secure"] = out["AIAgentObserveSecure"].notna().astype(float)
    ai_tool_now = (
        out["AIToolCurrently partially AI"].fillna("").astype(str)
        + ";"
        + out["AIToolCurrently mostly AI"].fillna("").astype(str)
    )
    out["ai_testing_review_deploy"] = contains_any(
        ai_tool_now,
        ["Testing code", "Committing and reviewing code", "Deployment and monitoring"],
    )
    out["agent_for_software_engineering"] = contains_any(
        out["AIAgent_Uses"],
        ["Software engineering"],
    )
    out.loc[out["AIAgent_Uses"].isna(), "agent_for_software_engineering"] = np.nan

    frustration = out["AIFrustration"].astype("string")
    out["frustr_almost_right"] = frustration.str.contains(
        "AI solutions that are almost right, but not quite", regex=False, na=False
    ).astype(float)
    out["frustr_debugging"] = frustration.str.contains(
        "Debugging AI-generated code is more time-consuming", regex=False, na=False
    ).astype(float)
    out["frustr_less_confident"] = frustration.str.contains(
        "I’ve become less confident in my own problem-solving", regex=False, na=False
    ).astype(float)
    out["frustr_understand"] = frustration.str.contains(
        "It’s hard to understand how or why the code works", regex=False, na=False
    ).astype(float)
    missing_frustration = out["AIFrustration"].isna()
    for col in [
        "frustr_almost_right",
        "frustr_debugging",
        "frustr_less_confident",
        "frustr_understand",
    ]:
        out.loc[missing_frustration, col] = np.nan

    out["workexp"] = pd.to_numeric(out["WorkExp"], errors="coerce")
    out["workexp_capped"] = out["workexp"].clip(lower=0, upper=50)
    out["manager"] = (out["ICorPM"] == "People manager").astype(float)
    out.loc[out["ICorPM"].isna(), "manager"] = np.nan

    out["professional_dev"] = (
        out["MainBranch"] == "I am a developer by profession"
    ).astype(float)
    out["devops_role"] = (
        out["DevType"] == "DevOps engineer or professional"
    ).astype(float)
    out["agent_daily"] = (
        out["AIAgents"] == "Yes, I use AI agents at work daily"
    ).astype(float)
    out["agent_weekly"] = (
        out["AIAgents"] == "Yes, I use AI agents at work weekly"
    ).astype(float)
    return out


def markdown_summary(
    overview: pd.DataFrame,
    descriptive: pd.DataFrame,
    gap_summary: pd.DataFrame,
    paired: pd.DataFrame,
    groups: pd.DataFrame,
    regressions: pd.DataFrame,
) -> str:
    def fmt(value: float, digits: int = 2) -> str:
        if pd.isna(value):
            return "NA"
        return f"{value:.{digits}f}"

    desc = descriptive.set_index("variable")
    main_gap = gap_summary.iloc[0]
    paired_prod = paired[paired["comparison"] == "productivity_score minus impact_collaboration"].iloc[0]

    reg_gap = regressions[
        (regressions["model"] == "M1_gap_score") & (regressions["term"] != "const")
    ].copy()
    reg_gap["abs_coef"] = reg_gap["coef"].abs()
    top_terms = reg_gap.sort_values("abs_coef", ascending=False).head(6)

    lines = [
        "# SO2025 AI Productivity Translation Gap Results",
        "",
        "## Core Sample",
        f"- Total raw responses: {int(overview.loc[overview.metric == 'raw_responses', 'value'].iloc[0]):,}",
        f"- AI-agent users at work: {int(overview.loc[overview.metric == 'ai_agent_users_at_work', 'value'].iloc[0]):,}",
        f"- Complete cases for main gap analysis: {int(main_gap['n_complete_gap_cases']):,}",
        "",
        "## Descriptive Pattern",
        f"- Individual productivity score mean: {fmt(main_gap['productivity_score_mean'])} / 5.",
        f"- Collaboration impact mean: {fmt(main_gap['collaboration_mean'])} / 5.",
        f"- Mean translation gap: {fmt(main_gap['gap_score_mean'])} Likert points.",
        f"- Wide-gap cases: {fmt(main_gap['wide_gap_pct'], 1)}% of complete AI-agent users.",
        f"- Agreement that AI agents increased productivity: {fmt(desc.loc['impact_productivity', 'agree_pct'], 1)}%.",
        f"- Agreement that AI agents improved team collaboration: {fmt(desc.loc['impact_collaboration', 'agree_pct'], 1)}%.",
        f"- Paired productivity-collaboration difference: {fmt(paired_prod['mean_difference'])}, z≈{fmt(paired_prod['z_approx'])}, p≈{paired_prod['p_approx']:.2e}.",
        "",
        "## Strongest Gap Predictors in M1",
    ]
    for _, row in top_terms.iterrows():
        sign = "positive" if row["coef"] > 0 else "negative"
        lines.append(
            f"- {row['term']}: {sign} association with gap, coef={fmt(row['coef'])}, robust SE={fmt(row['robust_se'])}, p≈{row['p_approx']:.2e}."
        )

    lines.extend(
        [
            "",
            "## Selected Group Means",
        ]
    )
    for group_var in ["tool_6plus", "high_trust", "frustr_almost_right", "frustr_debugging", "manager"]:
        sub = groups[groups["group_variable"] == group_var]
        if sub.empty:
            continue
        label = sub["group_label"].iloc[0]
        yes = sub[sub["group_value"] == "yes"]
        no = sub[sub["group_value"] == "no"]
        if yes.empty or no.empty:
            continue
        lines.append(
            f"- {label}: gap yes={fmt(yes['gap_mean'].iloc[0])}, no={fmt(no['gap_mean'].iloc[0])}; wide-gap yes={fmt(yes['wide_gap_pct'].iloc[0], 1)}%, no={fmt(no['wide_gap_pct'].iloc[0], 1)}%."
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    schema = pd.read_csv(SCHEMA_CSV)
    schema.to_csv(OUT_DIR / "schema_snapshot.csv", index=False)

    df = pd.read_csv(PUBLIC_CSV, usecols=ANALYSIS_COLUMNS, low_memory=False)
    parsed = parse_likert_matrix(df)
    df = pd.concat([df, parsed], axis=1)

    df["ai_agent_user_at_work"] = df["AIAgents"].astype("string").str.startswith(
        "Yes, I use AI agents at work", na=False
    )
    df = add_predictors(df)

    productivity_inputs = ["impact_productivity", "impact_time_reduction", "impact_automation"]
    df["productivity_score_lenient"] = df[productivity_inputs].mean(axis=1, skipna=True)
    df.loc[df[productivity_inputs].isna().all(axis=1), "productivity_score_lenient"] = np.nan
    df["productivity_score"] = df[productivity_inputs].mean(axis=1, skipna=False)
    df["gap_score"] = df["productivity_score"] - df["impact_collaboration"]
    df["gap_productivity_item"] = df["impact_productivity"] - df["impact_collaboration"]
    df["gap_time_reduction"] = df["impact_time_reduction"] - df["impact_collaboration"]
    df["gap_automation"] = df["impact_automation"] - df["impact_collaboration"]
    df["wide_gap"] = (
        (df["productivity_score"] >= 4) & (df["impact_collaboration"] <= 3)
    ).astype(float)
    df.loc[df[["productivity_score", "impact_collaboration"]].isna().any(axis=1), "wide_gap"] = np.nan
    df["wide_gap_strict"] = (
        (df["productivity_score"] >= 4) & (df["impact_collaboration"] <= 2)
    ).astype(float)
    df.loc[df[["productivity_score", "impact_collaboration"]].isna().any(axis=1), "wide_gap_strict"] = np.nan

    main = df[df["ai_agent_user_at_work"]].copy()
    complete_gap = main.dropna(subset=["productivity_score", "impact_collaboration", "gap_score"])
    lenient_gap = main.dropna(subset=["productivity_score_lenient", "impact_collaboration"])

    sample_construction = pd.DataFrame(
        [
            {"screening_criterion": "Raw survey responses", "n_satisfying_criterion": int(len(df)), "excluded_relative_to_ai_agent_users": np.nan},
            {
                "screening_criterion": "AI-agent users at work",
                "n_satisfying_criterion": int(main.shape[0]),
                "excluded_relative_to_ai_agent_users": 0,
            },
            {
                "screening_criterion": "Complete all three individual productivity items",
                "n_satisfying_criterion": int(main.dropna(subset=productivity_inputs).shape[0]),
                "excluded_relative_to_ai_agent_users": int(main.shape[0] - main.dropna(subset=productivity_inputs).shape[0]),
            },
            {
                "screening_criterion": "Complete collaboration impact item",
                "n_satisfying_criterion": int(main.dropna(subset=["impact_collaboration"]).shape[0]),
                "excluded_relative_to_ai_agent_users": int(main.shape[0] - main.dropna(subset=["impact_collaboration"]).shape[0]),
            },
            {
                "screening_criterion": "Strict complete gap cases",
                "n_satisfying_criterion": int(complete_gap.shape[0]),
                "excluded_relative_to_ai_agent_users": int(main.shape[0] - complete_gap.shape[0]),
            },
            {
                "screening_criterion": "Lenient gap cases used before strict correction",
                "n_satisfying_criterion": int(lenient_gap.shape[0]),
                "excluded_relative_to_ai_agent_users": int(main.shape[0] - lenient_gap.shape[0]),
            },
        ]
    )

    missingness = pd.DataFrame(
        [
            {"variable": col, "missing_main_ai_agent_users": int(main[col].isna().sum()), "missing_strict_gap_cases": int(complete_gap[col].isna().sum())}
            for col in [
                *productivity_inputs,
                "impact_collaboration",
                "AIFrustration",
                "ToolCountWork",
                "AIAcc",
                "WorkExp",
                "ICorPM",
                "PlatformHaveWorkedWith",
                "OfficeStackAsyncHaveWorkedWith",
                "SOFriction",
            ]
        ]
    )

    overview = pd.DataFrame(
        [
            {"metric": "raw_responses", "value": len(df)},
            {"metric": "ai_tool_users_daily_weekly_monthly", "value": int(df["AISelect"].astype("string").str.startswith("Yes", na=False).sum())},
            {"metric": "ai_agent_users_at_work", "value": int(main.shape[0])},
            {"metric": "complete_gap_cases", "value": int(complete_gap.shape[0])},
            {"metric": "strict_complete_gap_cases", "value": int(complete_gap.shape[0])},
            {"metric": "lenient_gap_cases_prior_version", "value": int(lenient_gap.shape[0])},
            {"metric": "strict_cases_removed_from_lenient", "value": int(lenient_gap.shape[0] - complete_gap.shape[0])},
            {"metric": "professional_developers_in_complete_gap_cases", "value": int((complete_gap["professional_dev"] == 1).sum())},
        ]
    )

    descriptive = describe_likert(
        main,
        [
            "impact_productivity",
            "impact_time_reduction",
            "impact_automation",
            "impact_collaboration",
            "impact_quality",
            "impact_learning",
            "impact_complex_problem",
        ],
    )

    gap_summary = pd.DataFrame(
        [
            {
                "n_complete_gap_cases": int(complete_gap.shape[0]),
                "productivity_score_mean": complete_gap["productivity_score"].mean(),
                "productivity_score_sd": complete_gap["productivity_score"].std(ddof=1),
                "collaboration_mean": complete_gap["impact_collaboration"].mean(),
                "collaboration_sd": complete_gap["impact_collaboration"].std(ddof=1),
                "gap_score_mean": complete_gap["gap_score"].mean(),
                "gap_score_sd": complete_gap["gap_score"].std(ddof=1),
                "gap_score_median": complete_gap["gap_score"].median(),
                "gap_positive_pct": (complete_gap["gap_score"] > 0).mean() * 100,
                "wide_gap_pct": complete_gap["wide_gap"].mean() * 100,
            }
        ]
    )

    paired = pd.DataFrame(
        [
            paired_difference(complete_gap, "productivity_score", "impact_collaboration"),
            paired_difference(complete_gap, "impact_time_reduction", "impact_collaboration"),
            paired_difference(complete_gap, "impact_automation", "impact_collaboration"),
            paired_difference(complete_gap, "impact_productivity", "impact_collaboration"),
        ]
    )

    groups = build_group_comparisons(complete_gap)

    regression_x = [
        "tool_6plus",
        "ai_trust_score",
        "frustr_almost_right",
        "frustr_debugging",
        "frustr_less_confident",
        "frustr_understand",
        "manager",
        "professional_dev",
        "devops_role",
        "workexp_capped",
        "agent_daily",
        "agent_weekly",
    ]
    extended_x = [
        *regression_x,
        "org_size_score",
        "remote_or_flexible",
        "platform_tool_count",
        "collab_doc_tool_count",
        "cloud_container_iac",
        "so_ai_friction_score",
        "agent_observe_secure",
        "ai_testing_review_deploy",
        "agent_for_software_engineering",
    ]
    professional_x = [col for col in regression_x if col != "professional_dev"]
    professional_only = complete_gap[complete_gap["professional_dev"] == 1].copy()
    software_agent_only = complete_gap[complete_gap["agent_for_software_engineering"] == 1].copy()
    regressions = pd.concat(
        [
            ols_hc1(complete_gap, "gap_score", regression_x, "M1_gap_score"),
            ols_hc1(complete_gap, "productivity_score", regression_x, "M2_productivity_score"),
            ols_hc1(complete_gap, "impact_collaboration", regression_x, "M3_collaboration"),
            ols_hc1(complete_gap, "wide_gap", regression_x, "M4_wide_gap_lpm"),
            ols_hc1(complete_gap, "gap_score", extended_x, "M5_gap_extended_controls"),
            ols_hc1(professional_only, "gap_score", professional_x, "M6_gap_professional_devs"),
            ols_hc1(software_agent_only, "gap_score", regression_x, "M7_gap_software_agent_users"),
            ols_hc1(complete_gap, "wide_gap_strict", extended_x, "M8_strict_wide_gap_extended_lpm"),
        ],
        ignore_index=True,
    )
    logistic_results = pd.concat(
        [
            logistic_mle(complete_gap, "wide_gap", extended_x, "L1_wide_gap_logit_extended"),
            logistic_mle(complete_gap, "wide_gap_strict", extended_x, "L2_strict_wide_gap_logit_extended"),
        ],
        ignore_index=True,
    )

    robustness_rows = []
    for label, frame in [
        ("Main complete cases", complete_gap),
        ("Professional developers only", professional_only),
        ("AI agents used for software engineering", software_agent_only),
    ]:
        robustness_rows.append(
            {
                "check": label,
                "n": int(frame.shape[0]),
                "gap_score_mean": frame["gap_score"].mean(),
                "wide_gap_pct": frame["wide_gap"].mean() * 100,
                "wide_gap_strict_pct": frame["wide_gap_strict"].mean() * 100,
                "gap_productivity_item_mean": frame["gap_productivity_item"].mean(),
                "gap_time_reduction_mean": frame["gap_time_reduction"].mean(),
                "gap_automation_mean": frame["gap_automation"].mean(),
            }
        )
    robustness = pd.DataFrame(robustness_rows)

    variable_audit_rows = []
    for col in ANALYSIS_COLUMNS + list(STATEMENTS.keys()) + [
        "productivity_score",
        "productivity_score_lenient",
        "gap_score",
        "gap_productivity_item",
        "gap_time_reduction",
        "gap_automation",
        "wide_gap",
        "wide_gap_strict",
        *regression_x,
        *extended_x,
    ]:
        if col not in df.columns:
            continue
        variable_audit_rows.append(
            {
                "variable": col,
                "non_missing_all": int(df[col].notna().sum()),
                "non_missing_ai_agent_users": int(main[col].notna().sum()) if col in main else np.nan,
                "unique_all": int(df[col].nunique(dropna=True)),
            }
        )
    variable_audit = pd.DataFrame(variable_audit_rows)

    overview.to_csv(OUT_DIR / "sample_overview.csv", index=False)
    sample_construction.to_csv(OUT_DIR / "sample_construction.csv", index=False)
    missingness.to_csv(OUT_DIR / "missingness_audit.csv", index=False)
    variable_audit.to_csv(OUT_DIR / "variable_audit.csv", index=False)
    descriptive.to_csv(OUT_DIR / "descriptive_likert.csv", index=False)
    gap_summary.to_csv(OUT_DIR / "gap_summary.csv", index=False)
    paired.to_csv(OUT_DIR / "paired_tests.csv", index=False)
    groups.to_csv(OUT_DIR / "group_comparisons.csv", index=False)
    regressions.to_csv(OUT_DIR / "regression_results.csv", index=False)
    logistic_results.to_csv(OUT_DIR / "logistic_results.csv", index=False)
    robustness.to_csv(OUT_DIR / "robustness_checks.csv", index=False)

    manuscript_table = pd.DataFrame(
        [
            {
                "Chi_tieu": "Diem nang suat ca nhan trung binh",
                "Gia_tri": round(gap_summary["productivity_score_mean"].iloc[0], 3),
            },
            {
                "Chi_tieu": "Diem tac dong phoi hop nhom trung binh",
                "Gia_tri": round(gap_summary["collaboration_mean"].iloc[0], 3),
            },
            {
                "Chi_tieu": "Khoang cach chuyen hoa nang suat trung binh",
                "Gia_tri": round(gap_summary["gap_score_mean"].iloc[0], 3),
            },
            {
                "Chi_tieu": "Ty le truong hop wide-gap (%)",
                "Gia_tri": round(gap_summary["wide_gap_pct"].iloc[0], 1),
            },
            {
                "Chi_tieu": "Dong y AI agents tang nang suat (%)",
                "Gia_tri": round(descriptive.loc[descriptive.variable == "impact_productivity", "agree_pct"].iloc[0], 1),
            },
            {
                "Chi_tieu": "Dong y AI agents cai thien phoi hop nhom (%)",
                "Gia_tri": round(descriptive.loc[descriptive.variable == "impact_collaboration", "agree_pct"].iloc[0], 1),
            },
        ]
    )
    manuscript_table.to_csv(OUT_DIR / "manuscript_core_table_vietnamese.csv", index=False)

    summary = markdown_summary(overview, descriptive, gap_summary, paired, groups, regressions)
    (OUT_DIR / "results_summary.md").write_text(summary, encoding="utf-8")

    print(summary)
    print(f"Wrote outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
