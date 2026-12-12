from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

root = Path(__file__).resolve().parent
a = pd.read_csv(root / "predictions.csv")
m = np.load(root / "masks.npz")
fig = plt.figure(figsize=(12, 7.3))
g = fig.add_gridspec(
    2,
    7,
    height_ratios=[1, 2.4],
    wspace=0.35,
    hspace=0.33,
    left=0.075,
    right=0.97,
    top=0.85,
    bottom=0.15,
)
d = a[a.track == 128]
for j, row in enumerate(d.itertuples()):
    ax = fig.add_subplot(g[0, j])
    im, ma, mb, _ = m[row.key]
    ax.imshow(im, cmap="gray", vmin=0.22, vmax=1.1, origin="lower")
    ax.contour(mb, [0.5], colors="#36e2d6", linewidths=1)
    ax.axis("off")
    ax.set_title(row.date[-2:] + ".06", fontsize=11)
ax = fig.add_subplot(g[1, :4])
for k, color in zip(
    ["A", "B", "M1", "M2"], ["#aa6522", "#057a76", "#324169", "#b6447d"]
):
    ax.plot(
        d.date.str[-2:].astype(int),
        d[k],
        marker="o",
        label=k,
        color=color,
        ls="--" if k == "M2" else "-",
    )
ax.set_xlabel("Июнь 2024 года, число")
ax.set_ylabel("Площадь, MSH")
ax.legend(ncol=4, frameon=False)
ax.set_title("Изменение площади в группе 244", loc="left", pad=10)
ax2 = fig.add_subplot(g[1, 4:])
ax2.set_title("Размер и видимость полутени", loc="left", pad=10)
for j, (k, title, col) in enumerate(
    [
        ("clear", "Выражена", "#057a76"),
        ("partial", "Частичная", "#324169"),
        ("not_visible", "Не видна", "#aa6522"),
    ]
):
    u = a[a.visual == k]
    ax2.scatter(
        np.random.default_rng(j).uniform(j - 0.22, j + 0.22, len(u)),
        u.A,
        s=16,
        alpha=0.72,
        color=col,
    )
ax2.set_xticks(range(3), ["Выражена", "Частичная", "Не видна"])
ax2.set_yscale("log")
ax2.set_ylabel("Площадь A, MSH")
for c in [ax, ax2]:
    c.spines[["top", "right"]].set_visible(False)
    c.grid(axis="y", alpha=0.2)
fig.suptitle(
    "Семь наблюдений одного кандидата на снимках SDO/HMI",
    fontsize=18,
    x=0.075,
    ha="left",
    y=0.97,
)
fig.text(
    0.075,
    0.035,
    "Бирюзовый контур соответствует методу B при радиусе 45 пикселей и пороге 0,16. Справа показаны все 138 наблюдений.",
    fontsize=10,
)
fig.savefig(root / "june.png", dpi=155)
