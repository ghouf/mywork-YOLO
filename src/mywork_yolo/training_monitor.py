"""Live local HTML report and snapshots of completed YOLO epochs."""
import base64
import csv
import io
import logging
import shutil
import time
import webbrowser
from pathlib import Path

LOG = logging.getLogger(__name__)
SCORE = "metrics/mAP50-95(B)"


def plot_history(rows):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    epochs = [int(row["epoch"]) for row in rows]
    panels = [
        ("Average precision", "metrics/mAP50(B)", SCORE, "mAP50", "mAP50–95"),
        ("Detection quality", "metrics/precision(B)", "metrics/recall(B)", "Precision", "Recall"),
        *[(title, f"train/{key}_loss", f"val/{key}_loss", "Train", "Validation")
          for title, key in [("Box loss", "box"), ("Class loss", "cls"), ("Distribution loss", "dfl")]],
        ("Learning rate", "lr/pg0", None, "Group 0", None),
    ]
    fig = Figure(figsize=(12, 6.8), dpi=115, layout="constrained")
    for ax, (title, a, b, first, second) in zip(fig.subplots(2, 3).flat, panels):
        for key, label, color in [(a, first, "#006c72"), (b, second, "#ce571a")]:
            if key:
                ax.plot(epochs, [float(r[key]) for r in rows], color=color,
                        marker="o", markersize=3, label=label)
        ax.set_title(title, loc="left", weight="bold", color="#16344a", pad=12)
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if a.startswith("metrics/"):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    output = io.BytesIO()
    fig.savefig(output, format="png")
    return base64.b64encode(output.getvalue()).decode("ascii")


class TrainingPaused(Exception):
    """Exit after a full save, before finalization strips optimizer state."""


class TrainingMonitor:
    def __init__(self, open_browser=True):
        self.open_browser = open_browser
        self.chart = ""
        self.summary = "Validation scores will appear after the first epoch."
        self.batch = 0
        self.last_refresh = 0

    def on_train_start(self, trainer):
        self.page = Path(trainer.save_dir) / "live.html"
        self.completed = trainer.start_epoch
        self.render(trainer, update_chart=bool(self.completed))
        print(f"Training dashboard: {self.page}", flush=True)
        if self.open_browser:
            try:
                webbrowser.open(self.page.resolve().as_uri())
            except (OSError, webbrowser.Error):
                LOG.warning("Open %s manually to see live metrics.", self.page)

    def on_train_epoch_start(self, trainer):
        self.batch = 0
        self.last_refresh = 0

    def on_train_batch_end(self, trainer):
        self.batch += 1
        if time.monotonic() - self.last_refresh >= 15:
            self.render(trainer)

    def on_model_save(self, trainer):
        completed = trainer.epoch + 1
        if completed % 10 == 0:
            last = Path(trainer.last)
            snapshot = last.with_name(f"epoch_{completed:03d}.pt")
            temp = snapshot.with_suffix(".tmp")
            shutil.copyfile(last, temp)
            temp.replace(snapshot)
            print(f"Saved checkpoint: {snapshot}", flush=True)
        self.completed = completed
        remaining = trainer.epochs - completed
        print(f"Saved epoch {completed}/{trainer.epochs} | {remaining} remaining.", flush=True)
        request = self.page.parent / "pause.request"
        if request.exists():
            request.unlink()
            if remaining > 0:
                self.render(trainer, update_chart=True, paused=True)
                raise TrainingPaused(f"Paused after epoch {completed}. Resume with --resume.")
        self.render(trainer, update_chart=True)

    def on_train_end(self, trainer):
        self.render(trainer, update_chart=True, finished=True)

    def render(self, trainer, update_chart=False, finished=False, paused=False):
        # A browser or plotting error must never stop training or checkpoint saving.
        try:
            if update_chart:
                with Path(trainer.csv).open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                best = max(rows, key=lambda r: (float(r[SCORE]), int(r["epoch"])))
                self.summary = (f'Latest mAP50–95: {float(rows[-1][SCORE]):.2%} &nbsp; '
                                f'Best: {float(best[SCORE]):.2%} at epoch {best["epoch"]}')
                self.chart = plot_history(rows)
            total = len(trainer.train_loader)
            epoch = min(trainer.epochs, getattr(trainer, "epoch", self.completed) + 1)
            if update_chart and finished:
                epoch = int(rows[-1]["epoch"])
            running = not (finished or paused)
            status = "Paused" if paused else ("Training" if running else "Finished")
            refresh = '<meta http-equiv="refresh" content="15">' if running else ""
            losses = ""
            if self.batch and trainer.tloss is not None:
                values = trainer.label_loss_items(trainer.tloss)
                losses = " &nbsp; ".join(f"{key}: {value:.4f}" for key, value in values.items())
            plot = f'<img src="data:image/png;base64,{self.chart}" alt="Training and validation trends">' if self.chart else ""
            html = f"""<!doctype html><html lang="en"><meta charset="utf-8">{refresh}
<title>TarkiZ training • {epoch}/{trainer.epochs}</title>
<style>
body {{max-width:1200px;margin:26px auto;padding:0 20px;font:17px/1.5 system-ui;color:#16344a}}
progress,img {{width:100%;accent-color:#006c72}} h1 {{font-size:26px;margin-bottom:5px}}
small {{color:#476175}} strong {{color:#006c72}}
</style>
<h1>TarkiZ · {status} · Epoch {epoch} of {trainer.epochs}</h1>
<p>{self.completed} epochs saved · {0 if finished else trainer.epochs - self.completed} remaining</p>
<small>Batch {self.batch:,} of {total:,} · Updated {time.strftime('%H:%M:%S')}</small>
<progress value="{self.batch}" max="{total}"></progress>
<p>{losses}</p><p><strong>{self.summary}</strong></p>{plot}</html>"""
            tmp = self.page.with_suffix(".tmp")
            tmp.write_text(html, encoding="utf-8")
            tmp.replace(self.page)
        except Exception:
            LOG.exception("Dashboard update failed. Training continues.")
        self.last_refresh = time.monotonic()

