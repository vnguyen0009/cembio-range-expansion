from pathlib import Path

import typer
from loguru import logger
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from tqdm import tqdm

from src.config import FIGURES_DIR, PROCESSED_DATA_DIR

app = typer.Typer()

# composite channel colours (1.22): mClover green, mScarlet red, mTagBFP blue (lightened: pure blue is unreadable on black)
SPECIES_TEXT_COLORS = {'mClover': '#00ff00', 'mScarlet': '#ff0000', 'mTagBFP': '#5c8cff'}


def species_label(ax, sample, loc='upper left', fontsize=8, fontweight='normal'):
    """Composite label: each strain of 'A-mClover x B-mScarlet[ x C-mTagBFP]' in its channel colour, separated by a space."""
    parts = []
    for tag in sample.replace(' (high density)', '').split(' x '):
        strain, fluor = tag.rsplit('-', 1)
        parts.append(TextArea(strain, textprops=dict(color=SPECIES_TEXT_COLORS[fluor], fontsize=fontsize,
                                                     fontweight=fontweight)))
    box = AnchoredOffsetbox(loc=loc, child=HPacker(children=parts, align='baseline', pad=0, sep=0.4 * fontsize),
                            frameon=False, pad=0, borderpad=0.4)
    ax.add_artist(box)
    return box


@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPRIATE ----
    input_path: Path = PROCESSED_DATA_DIR / "dataset.csv",
    output_path: Path = FIGURES_DIR / "plot.png",
    # -----------------------------------------
):
    # ---- REPLACE THIS WITH YOUR OWN CODE ----
    logger.info("Generating plot from data...")
    for i in tqdm(range(10), total=10):
        if i == 5:
            logger.info("Something happened for iteration 5.")
    logger.success("Plot generation complete.")
    # -----------------------------------------


if __name__ == "__main__":
    app()
