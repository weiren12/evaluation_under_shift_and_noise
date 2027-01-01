# %%
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font

# Change this line to set your default folder
DEFAULT_SAVE_PATH = "SET YOUR DEFAULT PATH IN YOUR DEVICE"

def _modelOrder(names):
    """Natural sort if every name ends with a number; else the order of the rows (modelList order)."""
    num = names.str.extract(r"(\d+)$")[0]
    if num.notna().all():
        return num.astype(int)                                        
    return pd.Series(pd.factorize(names)[0], index=names.index)      

def _pivotBySnr(meanResult, table, col, snr_col):
    n = _modelOrder(meanResult["ModelName"])  
    snr = meanResult[snr_col].round().astype(int)                        
    piv = (pd.DataFrame({"n": n, "ModelName": meanResult["ModelName"], "SNR": snr, "v": table[col]})
           .pivot(index=["n", "ModelName"], columns="SNR", values="v")
           .sort_index(level="n").reset_index(level="n", drop=True).reset_index())
    piv.columns.name = None
    return piv


def _formatSheet(ws, width=9):
    for c in ws[1]:
        c.font = Font(bold=True)
        c.alignment = Alignment(horizontal="center")
    for row in ws.iter_rows(min_row=2, min_col=2):
        for c in row:
            c.number_format = "0.00"
    ws.freeze_panes = "B2"
    ws.column_dimensions["A"].width = 14
    for i in range(2, ws.max_column + 1):
        ws.column_dimensions[ws.cell(1, i).column_letter].width = width


def writeSortedSheets(writer, meanResult, stdResult, cols, snr_col):
    for col in cols:
        for stat, table in (("mean", meanResult), ("std", stdResult)):
            name = f"{col}_{stat}"[:31]                                  
            _pivotBySnr(meanResult, table, col, snr_col).to_excel(writer, sheet_name=name, index=False)
            _formatSheet(writer.sheets[name])

def writeSnrMeanStd(writer, meanResult, stdResult, cols, snr_col, decimals):
    for col in cols:
        m = _pivotBySnr(meanResult, meanResult, col, snr_col).set_index("ModelName")
        s = _pivotBySnr(meanResult, stdResult, col, snr_col).set_index("ModelName")
        out = pd.DataFrame(index=m.index)
        for snr in m.columns:
            out[f"{snr}_mean"] = m[snr].map(lambda v: round(v, decimals))   
            out[f"{snr}_std"] = s[snr].map(lambda v: round(v, decimals))
        name = f"{col}_mean_std"[:31]
        out.reset_index().to_excel(writer, sheet_name=name, index=False)
        _formatSheet(writer.sheets[name])

def writeSnrMeanPlusStd(writer, meanResult, stdResult, cols, snr_col, decimals):
    for col in cols:
        m = _pivotBySnr(meanResult, meanResult, col, snr_col).set_index("ModelName")
        s = _pivotBySnr(meanResult, stdResult, col, snr_col).set_index("ModelName")
        out = pd.DataFrame(index=m.index)
        for snr in m.columns:
            out[snr] = m[snr].map(lambda x: f"{x:.{decimals}f}") + " ± " + s[snr].map(lambda x: f"{x:.{decimals}f}")
        name = f"{col}_mean±std"[:31]
        out.reset_index().to_excel(writer, sheet_name=name, index=False)
        _formatSheet(writer.sheets[name], width=14)


def saveResultsExcel(results_saved, excelFileName, decimals=2, block_size=5,
                     selected_cols=("Recall",),                      
                     savePath=DEFAULT_SAVE_PATH,
                     sorted_cols=("Recall", "TimeTest(ms)"), snr_col="Noise (dB)"):   # NEW
    df = results_saved.copy()

    # Build the full output path from the two inputs (folder and file name)
    save_dir = Path(savePath)
    save_dir.mkdir(parents=True, exist_ok=True)
    full_path = f"{save_dir}\\{excelFileName}"

    # Number each model's runs in order: runs 1-5 -> block 1, runs 6-10 -> block 2, ...
    df["Block"] = df.groupby("ModelName").cumcount() // block_size + 1

    # Columns to average (everything except name, iteration and block)
    metric_cols = [c for c in df.columns if c not in ["ModelName", "Iteration", "Block"]]

    # Mean and std per model for every block of 5 (Block column removed from output)
    meanResult = df.groupby(["ModelName", "Block"], sort=False)[metric_cols].mean().reset_index().drop(columns="Block")
    stdResult = df.groupby(["ModelName", "Block"], sort=False)[metric_cols].std().reset_index().drop(columns="Block")

    # "mean ± std" table for reports (text)
    results_summary = meanResult[["ModelName"]].copy()
    for col in metric_cols:
        mean_str = meanResult[col].map(lambda x: f"{x:.{decimals}f}")
        std_str = stdResult[col].map(lambda x: f"{x:.{decimals}f}")
        results_summary[col] = mean_str + " ± " + std_str

    # Mean and std in separate, side-by-side numeric columns
    mean_std_cols = meanResult[["ModelName"]].copy()
    for col in metric_cols:
        mean_std_cols[f"{col}_mean"] = meanResult[col].round(decimals)
        mean_std_cols[f"{col}_std"] = stdResult[col].round(decimals)

    # Only Recall, train time (s) and epoch, mean and std in separate columns
    missing = [c for c in selected_cols if c not in metric_cols]
    if missing:
        raise KeyError(f"Columns not found in results: {missing}. Available: {metric_cols}")

    selected_mean_std = meanResult[["ModelName"]].copy()
    for col in selected_cols:
        selected_mean_std[f"{col}_mean"] = meanResult[col].round(decimals)
        selected_mean_std[f"{col}_std"] = stdResult[col].round(decimals)

    # Save everything into one Excel file
    with pd.ExcelWriter(full_path, engine="openpyxl") as writer:   # CHANGED: engine set, needed for the formatting
        results_saved.to_excel(writer, sheet_name="Raw", index=False)
        meanResult.to_excel(writer, sheet_name="Mean", index=False)
        stdResult.to_excel(writer, sheet_name="Std", index=False)
        results_summary.to_excel(writer, sheet_name="Mean±Std", index=False)
        mean_std_cols.to_excel(writer, sheet_name="Mean_Std", index=False)
        if snr_col in meanResult.columns:                                                # CHANGED: replaces Recall_Time_Epoch
            writeSnrMeanStd(writer, meanResult, stdResult, selected_cols, snr_col, decimals)
            writeSnrMeanPlusStd(writer, meanResult, stdResult, selected_cols, snr_col, decimals)   # NEW
            writeSortedSheets(writer, meanResult, stdResult, sorted_cols, snr_col)
        else:                                                                            # no SNR column: old sheet
            selected_mean_std.to_excel(writer, sheet_name="Recall_Time_Epoch", index=False)

    print(f"Saved to {full_path}")
    return meanResult, stdResult, results_summary