
# ---------------------------------------------------------------------------
# Report layout constants (points, 1 pt = 1/72 inch)
# ---------------------------------------------------------------------------

const PDF_FULL  = 600   # figure* / \textwidth  (42 pica)
const PDF_COL   = 1.0 * PDF_FULL   # figure  / \linewidth  (single column)
const PDF_HALF  = 1.0 * PDF_FULL   # 0.49\textwidth subfigure in figure*
const PDF_THIRD = 1.0 * PDF_FULL   # 0.32\textwidth subfigure in figure*

const FONT_SIZE = 10
const REPORT_FONT = "Charter"

# Shared colour palettes
const STATE_COLORS = [:crimson, :royalblue, :forestgreen]       # 3-state / exponent colouring
const ENSEMBLE_COLORS = [:steelblue, :forestgreen, :darkorange] # noise / ensemble levels

# PDF output directory — set by each analysis script via set_pdf_dir()
const _PDF_DIR = Ref("")
function set_pdf_dir(d::String)
    _PDF_DIR[] = d
    mkpath(d)
end

"""
    save_figure(fig, outpath)

Save a PNG to `outpath` (at 3x resolution) and, if a PDF directory has been
configured via `set_pdf_dir`, also save a PDF with 1 pt-per-unit scaling
(so the Figure's `size` is interpreted directly in points).
"""
function save_figure(fig, outpath::String)
    save(outpath, fig; px_per_unit=3)
    pdf_dir = _PDF_DIR[]
    if !isempty(pdf_dir)
        name = first(splitext(basename(outpath)))
        save(joinpath(pdf_dir, "$name.pdf"), fig; pt_per_unit=1)
    end
end

# Set CairoMakie theme for report-quality output
set_theme!(Theme(
    fontsize = FONT_SIZE,
    fonts = (
        regular = REPORT_FONT,
        bold = "$REPORT_FONT Bold",
        italic = "$REPORT_FONT Italic",
        bold_italic = "$REPORT_FONT Bold Italic",
    ),
))

# Legacy helper
const FIG_RESOLUTION = (round(Int, PDF_FULL), round(Int, PDF_FULL * 3 / 4))

function _fig_ax(layout=(1, 1); resolution=FIG_RESOLUTION)
    fig = Figure(; size=resolution, fontsize=FONT_SIZE)
    axes = [Axis(fig[i, j]) for i in 1:layout[1], j in 1:layout[2]]
    return fig, axes
end

# ---------------------------------------------------------------------------
# Plot sub-files (split by analysis section for readability)
# ---------------------------------------------------------------------------

include("plots_deterministic.jl")
include("plots_sde.jl")
include("plots_assimilation.jl")
include("plots_forecast.jl")
