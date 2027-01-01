"""Chart, Critique, Repeat: generate -> run -> review -> improve -> explain.

GROQ_API_KEY must already be present in the environment before an LLM call.
"""
import base64
import os
import re
import traceback

import matplotlib

matplotlib.use("Agg")  # draw to files, never to a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from langchain_core.messages import HumanMessage, SystemMessage

try:  # local runs: read GROQ_API_KEY from a .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

CODER_MODEL = os.getenv("CODER_MODEL", "openai/gpt-oss-120b")
VISION_MODEL = os.getenv("VISION_MODEL", "qwen/qwen3.8-27b")  # can read images
MAX_FIXES = 2


# ---------------------------------------------------------------- LLM call
def ask(system, user, images=(), model=None):
    """One LLM call. If images are given, the vision model is used."""
    from langchain_groq import ChatGroq

    model = model or (VISION_MODEL if images else CODER_MODEL)
    extra = {"reasoning_format": "hidden"} if "qwen" in model else {}
    llm = ChatGroq(model=model, temperature=0.2, max_retries=5, **extra)

    if images:
        content = [{"type": "text", "text": user}]
        for path in images:
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"}})
    else:
        content = user

    reply = llm.invoke([SystemMessage(content=system), HumanMessage(content=content)])
    return re.sub(r"<think>.*?</think>", "", reply.content, flags=re.S).strip()


# ---------------------------------------------------------------- Step 2: data
def load_data(file):
    """Read a CSV or Excel file (path or uploaded file object)."""
    name = str(getattr(file, "name", file)).lower()
    df = pd.read_excel(file) if name.endswith((".xlsx", ".xls")) else pd.read_csv(file)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def profile_data(df):
    """Short text description of the data, sent to the LLM."""
    lines = [f"Rows: {len(df)}, Columns: {df.shape[1]}, Duplicate rows: {df.duplicated().sum()}",
             "", "Columns:"]
    for col in df.columns:
        s = df[col]
        info = f"- {col} | dtype={s.dtype} | missing={s.isna().sum()} | unique={s.nunique()}"
        if pd.api.types.is_numeric_dtype(s):
            info += f" | min={s.min()}, mean={s.mean():.2f}, max={s.max()}"
        elif "date" in col.lower():
            d = pd.to_datetime(s, errors="coerce")
            info += f" | date stored as text, range {d.min():%Y-%m-%d} to {d.max():%Y-%m-%d}"
        elif s.nunique() <= 15:
            info += f" | values={s.dropna().unique().tolist()}"
        else:
            info += f" | examples={s.dropna().unique()[:5].tolist()}"
        lines.append(info)
    lines += ["", "First 5 rows:", df.head().to_string(index=False)]
    return "\n".join(lines)


# ---------------------------------------------------------------- Step 3: coder
CODER_RULES = """You are an expert Python data visualization programmer.
Rules:
1. A pandas DataFrame named df is already loaded. Never read or create data files.
2. Use only pandas (pd), numpy (np), matplotlib.pyplot (plt) and seaborn (sns).
3. Work on a copy: data = df.copy(). Convert date columns with pd.to_datetime.
4. Handle missing values before plotting.
5. Put the exact table you plot in a variable named chart_data (a DataFrame or Series).
6. Choose the right chart type: trend over time = line, compare categories = sorted bar,
   relationship between two numbers = scatter, distribution = histogram or box.
7. Add a clear title and axis labels with units. No overlapping labels. Never use two y-axes
   unless the question asks for two measures.
8. Check the meaning of the measure: use sum for totals such as revenue, mean for marks,
   temperature or ratings.
9. Finish with plt.tight_layout() and plt.savefig(save_path, dpi=120, bbox_inches="tight").
   save_path is already defined. Do not call plt.show().
10. Reply with Python code only. No explanation."""


def clean_code(reply):
    """Keep only the code, removing ``` marks and extra text."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, flags=re.S | re.I)
    code = max(blocks, key=len) if blocks else reply.replace("```", "")
    return code.strip()


def write_code(question, profile):
    return clean_code(ask(CODER_RULES, f"DATA PROFILE:\n{profile}\n\nQUESTION: {question}"))


# ---------------------------------------------------------------- Step 4: run
BLOCKED = re.compile(
    r"\b(import\s+(os|sys|subprocess|shutil|socket|requests)|from\s+(os|sys|subprocess|shutil)\b"
    r"|__import__|eval\s*\(|exec\s*\(|open\s*\(|os\.environ|getenv|read_csv|to_csv)")


def run_code(code, df, save_path):
    """Run AI-written code. Returns (ok, error_message, chart_data).

    The blocked-word check is a basic guard, not a real sandbox. Run only on
    your own machine or in your own Colab session.
    """
    hit = BLOCKED.search(code)
    if hit:
        return False, f"Blocked unsafe code: '{hit.group(0)}' is not allowed.", None

    folder = os.path.dirname(save_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    if os.path.exists(save_path):
        os.remove(save_path)

    scope = {"df": df.copy(), "pd": pd, "np": np, "plt": plt, "sns": sns, "save_path": save_path}
    try:
        plt.close("all")
        sns.set_theme(style="whitegrid")
        exec(code, scope)
        if not os.path.exists(save_path):
            return False, "The code ran but did not save a chart to save_path.", None
        return True, "", scope.get("chart_data")
    except Exception:
        return False, traceback.format_exc(limit=3), None
    finally:
        plt.close("all")


def run_with_fixes(code, question, profile, df, save_path):
    """Run the code; on failure send the error back to the coder (max 2 tries)."""
    errors = []
    for attempt in range(MAX_FIXES + 1):
        ok, error, chart_data = run_code(code, df, save_path)
        if ok:
            return {"ok": True, "code": code, "path": save_path,
                    "chart_data": chart_data, "errors": errors}
        errors.append(error)
        if attempt < MAX_FIXES:
            code = clean_code(ask(
                CODER_RULES,
                f"DATA PROFILE:\n{profile}\n\nQUESTION: {question}\n\n"
                f"This code failed:\n{code}\n\nERROR:\n{error}\n\nReturn the fixed code."))
    return {"ok": False, "code": code, "path": None, "chart_data": None, "errors": errors}


# ---------------------------------------------------------------- Step 5: critic
CRITIC_RULES = """You are a strict data visualization reviewer.
Look at the chart image (if given) and the code. Reply in exactly this format:

SCORES
Clarity: x/10
Accuracy: x/10
Design: x/10
Chart type: x/10

MISLEADING RISK
One sentence on what could mislead a reader.

FIXES
1. short, specific fix
2. short, specific fix
(maximum 4 fixes, most important first; do not ask for extra data or extra measures)"""


def critique(question, profile, code, chart_path):
    text = f"QUESTION: {question}\n\nDATA PROFILE:\n{profile}\n\nCODE:\n{code}"
    try:
        return ask(CRITIC_RULES, text, images=[chart_path])
    except Exception as e:  # vision model unavailable: review the code only
        note = f"(Image review failed: {type(e).__name__}. Reviewed the code only.)\n\n"
        return note + ask(CRITIC_RULES, text)


# ---------------------------------------------------------------- Step 6: improve
def improve_code(question, profile, code, feedback):
    return clean_code(ask(
        CODER_RULES,
        f"DATA PROFILE:\n{profile}\n\nQUESTION: {question}\n\nOLD CODE:\n{code}\n\n"
        f"REVIEWER FEEDBACK:\n{feedback}\n\n"
        "Improve the code. Change only what the FIXES mention and keep everything else."))


def compare_charts(question, v1_path, v2_path):
    """V2 is not always better, so check both. Returns (winner, reason)."""
    try:
        reply = ask(
            "You compare two charts answering the same question. The first image is V1, "
            "the second is V2. Reply as: WINNER: V1 or V2, then REASON: one sentence.",
            f"QUESTION: {question}", images=[v1_path, v2_path])
    except Exception as e:
        return "V2", f"Comparison skipped ({type(e).__name__}). Please compare by eye."
    winner = re.search(r"WINNER\W*(V[12])", reply, flags=re.I)
    reason = re.search(r"REASON\W*(.+)", reply, flags=re.I | re.S)
    return (winner.group(1).upper() if winner else "V2",
            reason.group(1).strip() if reason else reply)


# ---------------------------------------------------------------- Step 7: explain
def explain(question, profile, code, chart_data):
    numbers = "not available"
    if chart_data is not None:
        numbers = chart_data.to_string()[:4000]
    return ask(
        "Write 3 or 4 short insights in plain English for a non-technical reader. "
        "Use only numbers that appear in PLOTTED DATA or can be directly read from it. "
        "Never invent numbers or causes. Use a bullet list.",
        f"QUESTION: {question}\n\nDATA PROFILE:\n{profile}\n\nCODE:\n{code}\n\n"
        f"PLOTTED DATA:\n{numbers}")


# ---------------------------------------------------------------- full loop
def run_agent(df, question, out_dir="outputs", progress=print):
    profile = profile_data(df)
    result = {"profile": profile, "v1": None, "v2": None, "feedback": "",
              "winner": "", "reason": "", "insights": ""}

    progress("1/5 Writing code for V1...")
    code = write_code(question, profile)
    v1 = run_with_fixes(code, question, profile, df, os.path.join(out_dir, "chart_v1.png"))
    result["v1"] = v1
    if not v1["ok"]:
        return result

    progress("2/5 Reviewing V1...")
    result["feedback"] = critique(question, profile, v1["code"], v1["path"])

    progress("3/5 Improving the chart (V2)...")
    code2 = improve_code(question, profile, v1["code"], result["feedback"])
    v2 = run_with_fixes(code2, question, profile, df, os.path.join(out_dir, "chart_v2.png"))
    result["v2"] = v2

    progress("4/5 Comparing V1 and V2...")
    if v2["ok"]:
        result["winner"], result["reason"] = compare_charts(question, v1["path"], v2["path"])
    else:
        result["winner"], result["reason"] = "V1", "V2 code failed to run, so V1 is kept."

    progress("5/5 Writing insights...")
    final = v2 if result["winner"] == "V2" else v1
    result["insights"] = explain(question, profile, final["code"], final["chart_data"])
    return result
