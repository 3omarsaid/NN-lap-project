from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from plotly.subplots import make_subplots

# === Member 5: Training & Comparison Curves ===


def history_figure(histories: dict[str, list[dict]], metric: str = "val_loss") -> go.Figure:
    figure = go.Figure()
    for label, history in histories.items():
        figure.add_trace(
            go.Scatter(
                x=[row["epoch"] for row in history],
                y=[row.get(metric) for row in history],
                mode="lines",
                name=label,
            )
        )
    figure.update_layout(
        xaxis_title="Epoch",
        yaxis_title=metric.replace("_", " ").title(),
        margin={"t": 35, "b": 35},
    )
    return figure


def comparison_bar_figure(df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Test Score and Generalization Gap across runs."""
    names = [str(idx) for idx in df.index]
    scores = df["Test Score"].fillna(0.0).tolist()
    gaps = df["Gen Gap"].fillna(0.0).tolist()

    figure = go.Figure(
        data=[
            go.Bar(
                name="Test Score",
                x=names,
                y=scores,
                text=[f"{v:.3f}" for v in scores],
                textposition="outside",
            ),
            go.Bar(
                name="Gen Gap (|val-train|)",
                x=names,
                y=gaps,
                text=[f"{v:.3f}" for v in gaps],
                textposition="outside",
            ),
        ]
    )
    figure.update_layout(
        barmode="group",
        title="Test Score vs. Generalization Gap",
        yaxis_title="Value",
        margin={"t": 45, "b": 40},
    )
    return figure


# === Member 6: Evaluation & Vision Diagnostic Plots ===


def feature_correlation_figure(
    df: pd.DataFrame, y: np.ndarray, task: str = "classification"
) -> go.Figure:
    """Plot numeric feature relationships with the target (Pearson r or Eta²)."""
    num_df = df.select_dtypes(include=[np.number]).copy()
    if num_df.empty:
        return go.Figure().update_layout(title="No numeric features available for correlation")

    scores: dict[str, float] = {}
    target_arr = np.asarray(y)
    is_multiclass = task == "classification" and len(np.unique(target_arr)) > 2

    if is_multiclass:
        for col in num_df.columns:
            vals = num_df[col].to_numpy(dtype=np.float64)
            valid = ~np.isnan(vals)
            if valid.sum() < 5 or np.std(vals[valid]) == 0:
                scores[col] = 0.0
                continue
            v_clean, y_clean = vals[valid], target_arr[valid]
            overall_mean = v_clean.mean()
            ss_total = float(((v_clean - overall_mean) ** 2).sum())
            ss_between = sum(
                float((y_clean == c).sum())
                * float((v_clean[y_clean == c].mean() - overall_mean) ** 2)
                for c in np.unique(y_clean)
            )
            scores[col] = float(ss_between / ss_total) if ss_total else 0.0
        x_label, title = "Class Separation (Eta²)", "Feature Separation Strength"
    else:
        y_float = target_arr.astype(np.float64)
        for col in num_df.columns:
            vals = num_df[col].to_numpy(dtype=np.float64)
            valid = ~np.isnan(vals) & ~np.isnan(y_float)
            if valid.sum() < 5 or np.std(vals[valid]) == 0 or np.std(y_float[valid]) == 0:
                scores[col] = 0.0
            else:
                scores[col] = float(np.corrcoef(vals[valid], y_float[valid])[0, 1])
        x_label, title = "Pearson r", "Feature-to-Target Correlation"

    ordered = sorted(scores.items(), key=lambda item: abs(item[1]))
    names = [k for k, _ in ordered]
    values = [v for _, v in ordered]
    colors = ["#1E40AF" if v >= 0 else "#D97706" for v in values]

    figure = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.2f}" if is_multiclass else f"{v:+.2f}" for v in values],
            textposition="outside",
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title="Feature",
        height=max(240, 28 * len(names) + 80),
        margin={"t": 45, "b": 40, "l": 120, "r": 40},
    )
    return figure


def confusion_matrix_figure(cm: list[list[int]] | np.ndarray, class_names: list[str]) -> go.Figure:
    matrix = np.asarray(cm)
    labels = (
        class_names
        if len(class_names) == matrix.shape[0]
        else [str(i) for i in range(matrix.shape[0])]
    )
    figure = go.Figure(
        data=go.Heatmap(
            z=matrix, x=labels, y=labels, text=matrix, texttemplate="%{text}", colorscale="Blues"
        )
    )
    figure.update_layout(
        title="Test Confusion Matrix",
        xaxis_title="Predicted Class",
        yaxis_title="True Class",
        yaxis={"autorange": "reversed"},
        height=380,
        margin={"t": 45, "b": 40},
    )
    return figure


def feature_maps_figure(
    feature_map_tensor: torch.Tensor, title: str = "CNN Spatial Feature Maps", max_maps: int = 8
) -> go.Figure:
    maps = feature_map_tensor[0].detach().cpu().numpy()
    count = min(max_maps, maps.shape[0])
    cols = 4
    rows = max(1, (count + cols - 1) // cols)
    figure = make_subplots(
        rows=rows, cols=cols, subplot_titles=[f"Filter {i}" for i in range(count)]
    )
    for idx in range(count):
        r, c = idx // cols + 1, idx % cols + 1
        figure.add_trace(
            go.Heatmap(z=maps[idx], colorscale="Viridis", showscale=False), row=r, col=c
        )
    figure.update_xaxes(showticklabels=False)
    figure.update_yaxes(showticklabels=False, autorange="reversed")
    figure.update_layout(title=title, height=220 * rows + 50, margin={"t": 55, "b": 20})
    return figure


def _unnormalize_image(
    img_tensor: torch.Tensor, mean: list[float] | None, std: list[float] | None
) -> np.ndarray:
    arr = img_tensor.detach().cpu().numpy()
    if mean is not None and std is not None and len(mean) == arr.shape[0]:
        m = np.array(mean, dtype=np.float32)[:, None, None]
        s = np.array(std, dtype=np.float32)[:, None, None]
        arr = arr * s + m
    return np.clip(arr, 0.0, 1.0)


def prediction_grid(
    images: torch.Tensor,
    truth: torch.Tensor,
    predicted: torch.Tensor,
    class_names: list[str],
    mean: list[float] | None = None,
    std: list[float] | None = None,
) -> go.Figure:
    count = min(16, len(images))
    figure = make_subplots(
        rows=4,
        cols=4,
        subplot_titles=[
            f"T: {class_names[int(truth[i])]} | P: {class_names[int(predicted[i])]}"
            for i in range(count)
        ],
    )
    for index in range(count):
        row, col = index // 4 + 1, index % 4 + 1
        arr = _unnormalize_image(images[index], mean, std)
        if arr.shape[0] == 1:
            figure.add_trace(
                go.Heatmap(z=arr[0], colorscale="gray", showscale=False), row=row, col=col
            )
            figure.update_yaxes(autorange="reversed", row=row, col=col)
        else:
            rgb_uint8 = (np.transpose(arr, (1, 2, 0)) * 255).astype(np.uint8)
            figure.add_trace(go.Image(z=rgb_uint8), row=row, col=col)
        correct = int(truth[index]) == int(predicted[index])
        figure.layout.annotations[index].font.color = "#059669" if correct else "#DC2626"
    figure.update_xaxes(showticklabels=False)
    figure.update_yaxes(showticklabels=False)
    figure.update_layout(height=700, margin={"t": 75, "b": 20})
    return figure
