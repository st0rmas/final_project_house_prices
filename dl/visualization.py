from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def save_learning_curves(histories, output_dir):
    """Сохраняет графики обучения по всем фолдам"""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for metric, title in [
        ("loss", "Loss"),
        ("rmse", "RMSE")
    ]:
        fig, ax = plt.subplots(figsize=(12, 6))

        for split, color in [
            ("train", "tab:blue"),
            ("val", "tab:orange")
        ]:
            key = f"{split}_{metric}"

            values = []
            best_values = []

            for history in histories:
                fold_values = history.get(key)

                if not fold_values:
                    continue

                values.append(fold_values)

                # История отдельного фолда
                ax.plot(
                    range(1, len(fold_values) + 1),
                    fold_values,
                    color=color,
                    alpha=0.2,
                    linewidth=1
                )

                # Значение метрики на лучшей эпохе фолда
                best_epoch = history.get("best_epoch")

                if best_epoch is not None:
                    best_value = fold_values[best_epoch - 1]
                    best_values.append(best_value)

                    ax.scatter(
                        best_epoch,
                        best_value,
                        color=color,
                        edgecolors="white",
                        linewidths=1,
                        s=70,
                        zorder=5
                    )

            if not values:
                continue

            # Усреднение истории по фолдам
            max_length = max(map(len, values))

            padded_values = [
                list(v) + [np.nan] * (max_length - len(v))
                for v in values
            ]

            mean_values = np.nanmean(padded_values, axis=0)

            ax.plot(
                range(1, max_length + 1),
                mean_values,
                color=color,
                linewidth=2.5,
                label=f"{split.capitalize()} Mean"
            )

            # Итоговая метрика по выбранным эпохам
            if best_values:
                final_value = np.mean(best_values)

                ax.axhline(
                    y=final_value,
                    color=color,
                    linestyle="--",
                    linewidth=1.5,
                    alpha=0.8,
                    label=f"{split.capitalize()} Selected: {final_value:.4f}"
                )

        ax.set_title(f"Train and Validation {title}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.legend()
        ax.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(output_dir / f"{metric}.png", dpi=150)

        plt.close(fig)