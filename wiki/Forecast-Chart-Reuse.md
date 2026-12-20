# Reusing the Forecast Charts

The probability curve and ROC figures on the Atlas `/prediction` page (step 5, "The probability curve produced by forecast()") are generic React components. They draw whatever `ForecastDataset` you pass them, so you can wire them to another app or to another `forecast()` run.

All paths are relative to `app/src/`.

## 1. Pick the component

| Component | File | Props | Shows |
|-----------|------|-------|-------|
| `ForecastChart` | `features/explorer/components/ForecastChart.tsx` | `dataset`, `threshold`, `cursorIndex?`, `onCursorChange?`, `overlayModel?` | Only the probability curve, with the threshold line and eruption days. Leave out both cursor props for a read-only chart. |
| `ForecastExplorer` | `features/explorer/components/ForecastExplorer.tsx` | `dataset`, `threshold`, `onThresholdChange`, `revealRows?` (default `true`) | `ForecastChart` plus the window scrubber, threshold and overlay selects, read-outs, a per-classifier table and a CSV download link. |
| `RocPanel` | `features/explorer/components/RocPanel.tsx` | `dataset`, `model`, `title`, `threshold` | One ROC curve, its AUC, an uncertainty band and a dot at the threshold. |
| `RocSimulation` | `features/explorer/components/RocSimulation.tsx` | `dataset`, `threshold`, `onThresholdChange` | One `RocPanel` per model, a threshold slider and confusion counts. |

Inside the Atlas, import them from the feature's public API rather than from their files:

```tsx
import {
  ForecastChart, ForecastExplorer, RocPanel, RocSimulation,
  type ForecastDataset,
} from "@/features/explorer";
```

## 2. Build a `ForecastDataset`

The type lives in `features/explorer/forecastDataset.ts`:

```ts
interface ForecastRow {
  time: number;                    // UTC epoch milliseconds
  values: Record<string, number>;  // "{model}_{field}" -> number
}

interface ForecastDataset {
  id: string;
  label: string;                   // Caption text, e.g. "OJN scenario 5.2"
  rows: readonly ForecastRow[];    // Sorted by time
  eruptionDates: readonly string[];// "YYYY-MM-DD", UTC
  models: readonly (readonly [key: string, label: string])[]; // First entry = primary series
  lookaheadDays: number;           // Use ForecastModel.day_to_forecast
  stepMinutes: number;             // Prediction window_step, in minutes
  downloadUrl?: string;            // Optional CSV link shown by ForecastExplorer
}
```

Rules for the data:

- **Column keys.** For each model key `M` in `models`, each row needs `M_probability`, `M_uncertainty`, `M_confidence` and `M_prediction`. These are the column names in `prediction/results/forecast-results_*.csv`, so you can pass that CSV's columns through unchanged. Missing keys read as `NaN`, or as `0` on the curve.
- **Primary series.** `models[0]` is the curve `ForecastChart` draws, and threshold summaries use it. Put `consensus` first.
- **Labels for the ROC curves** come from `eruptionDates` and `lookaheadDays`. A window counts as positive when it starts in `[eruption − lookaheadDays, end of the eruption day)`. To match the Python evaluation, set `lookaheadDays` to the same `day_to_forecast`.
- **Times are UTC.** Parse the CSV `datetime` column as UTC (append `Z`), as `forecastReplay.ts` does.

### Loading from a `forecast-results_*.csv`

This is the `forecastReplay.ts` pattern, generalised:

```ts
export function datasetFromCsv(
  csv: string,
  opts: Omit<ForecastDataset, "rows">,
): ForecastDataset {
  const [header, ...lines] = csv.trim().split(/\r?\n/);
  const columns = header!.split(",");
  const rows = lines.map((line) => {
    const cells = line.split(",");
    return {
      time: Date.parse(cells[0]!.replace(" ", "T") + "Z"),
      values: Object.fromEntries(
        columns.slice(1).map((key, i) => [key, Number(cells[i + 1])]),
      ),
    };
  });
  return { ...opts, rows };
}

const dataset = datasetFromCsv(await (await fetch(url)).text(), {
  id: "lekr-2025",
  label: "LEKR forecast",
  eruptionDates: ["2025-06-01"],
  models: [["consensus", "Consensus"], ["RandomForestClassifier", "Random forest"]],
  lookaheadDays: 2,
  stepMinutes: 10,
  downloadUrl: url,
});
```

Build the dataset once (module scope or `useMemo`). `rocAnalysis.ts` caches its labels in a `WeakMap` keyed by the dataset object, so building a new object on every render throws that cache away.

## 3. Wire it up

The components own no threshold state: the parent holds it. Share one `threshold` between the chart and the ROC curves so the line and the ROC dot move together, as `PredictionWalkthrough.tsx` does:

```tsx
function ForecastResult({ dataset }: { dataset: ForecastDataset }) {
  const [threshold, setThreshold] = useState(0.7);
  return (
    <>
      <ForecastExplorer dataset={dataset} threshold={threshold}
        onThresholdChange={setThreshold} revealRows={false} />
      <RocSimulation dataset={dataset} threshold={threshold}
        onThresholdChange={setThreshold} />
    </>
  );
}

// Read-only, for a dashboard tile:
<ForecastChart dataset={dataset} threshold={0.7} />
```

The Atlas uses 0.7, the `plot_threshold` of the recorded scenario. The Python default, `ERUPTION_PROBABILITY_THRESHOLD`, is 0.5. Use whichever threshold the run you are showing used.

## 4. Copying into a different app

In another repository, copy these files. Keep the `@/` alias (point it at `src/`) or rewrite the imports.

| Group | Files |
|-------|-------|
| Charts | `features/explorer/components/{ForecastChart,ForecastExplorer,RocPanel,RocSimulation}.tsx` |
| Data and maths | `features/explorer/forecastDataset.ts`, `features/explorer/rocAnalysis.ts` |
| Chart kit | `components/lab/ChartAxes.tsx`, `components/lab/ScrollRegion.tsx` (used by `DataTable`), `lib/scale.ts` |
| Controls (Explorer / Simulation only) | `components/lab/{DataTable,ResultOutput,SelectField,LabSectionTitle}.tsx` |
| Helpers | `hooks/useElementWidth.ts`, `lib/format.ts`, `lib/time.ts`, `lib/utils.ts` (`cn`) |
| Styles | `styles/charts.css`, `styles/prediction.css`, and the custom properties they use from `styles/tokens.css` |

Changes to make while copying:

- **`forecastDataset.ts`** imports `forecastReplay.ts` and a CSV from the repo's `assets/` folder just to build `RECORDED_FORECAST`. Delete `RECORDED_FORECAST` and those two imports, and supply your own dataset.
- **npm packages:** `react` 19, `lucide-react` (the download icon), `clsx` and `tailwind-merge` (for `cn`).
- **CSS variables** the styles expect: `--color-ink`, `--color-muted`, `--color-line`, `--color-paper`, `--color-surface`, `--color-accent-2`, `--color-terracotta`, `--color-terracotta-soft`, `--color-amber`, `--color-rose`, `--color-burgundy`, `--color-burgundy-soft`, `--color-ember`, `--color-caution`, `--color-success`, `--font-mono`. `--color-amber` and `--color-rose` are used only by the `RocPanel` palette. Copy their definitions from `tokens.css`, or map them to the host app's theme.
- If you only need `ForecastChart`, you can skip the Controls group and `rocAnalysis.ts`.

## 5. Restyling: colour, line style and transparency

The charts take no style props. Every visual detail comes from a CSS class in `styles/prediction.css`, and the colours are design-token variables, so you restyle them by overriding CSS. You don't need to edit the components.

### `ForecastChart` parts

| Part | Class | Default |
|------|-------|---------|
| Primary probability curve | `.pwr-line` | `stroke: var(--color-terracotta)`, `stroke-width: 2` |
| Fill under the curve, below the threshold | `.pwr-area` | `fill: var(--color-success)`, `fill-opacity: 0.18` |
| Fill under the curve, above the threshold | `.pwr-area-hot` | `fill: var(--color-ember)`, `fill-opacity: 0.3` |
| Overlay model curve (`overlayModel`) | `.pwr-focus` | `stroke: var(--color-burgundy)`, `stroke-width: 1.5`, `opacity: 0.7` |
| Threshold line | `.pwr-threshold` | `stroke: var(--color-ember)`, `stroke-dasharray: 5 4` |
| Eruption marker line | `.pwr-eruption` | Same rule as the threshold line |
| Threshold and eruption labels | `.pwr-threshold-text`, `.pwr-eruption-text` | `fill: var(--color-ember)`, `font-size: 12px` |
| Eruption-day band | `.pwr-eruption-day` | `fill: var(--color-ember)`, `fill-opacity: 0.12` |
| Scrub cursor line | `.pwr-cursor` | `stroke: var(--color-ink)`, `stroke-width: 1` |
| Cursor dot | `.pwr-dot` | `fill: var(--color-terracotta)`, `stroke: var(--color-surface)`, `stroke-width: 2` |
| Gridlines and axis text | `.chart-grid`, `.chart-axis`, `.chart-axis-title` (`styles/charts.css`) | `var(--color-line)`, `var(--color-muted)` |

The chart height (230 px) and padding are constants at the top of `ForecastChart.tsx`. The width follows the container.

### `RocPanel` parts

| Part | Selector | Default |
|------|----------|---------|
| Per-model colour (curve, band, dot, AUC label) | `rocColor()` in `RocPanel.tsx` | The first model is `var(--color-ink)`. The others cycle through `PALETTE`: amber, burgundy, success, rose, terracotta. |
| ROC curve | `.roc-panel polyline` | Model colour, `stroke-width: 2` (set as SVG attributes) |
| Uncertainty band | `.roc-panel polygon` | Model colour, `fill-opacity: 0.16` (set as SVG attributes) |
| Chance diagonal | `.roc-chance` | `stroke: var(--color-muted)`, `stroke-dasharray: 4 3` |
| Threshold guide lines | `.roc-guide` | `stroke: var(--color-ink)`, dashed `3 3`, `opacity: 0.6` |
| Threshold dot | `.roc-dot` | Model colour, white ring (`stroke: var(--color-surface)`) |
| Title and AUC label | `.roc-title`, `.roc-legend` | 13 px and 12 px, weight 600 |

The ROC curve and band have no class of their own and get their colour from SVG attributes. A CSS property beats an SVG presentation attribute, so the `.roc-panel polyline` / `.roc-panel polygon` selectors above still override them. Per-model colours can't be changed from CSS by model name. To change them, edit `PALETTE` or `rocColor()`, or order `dataset.models` so each model gets the colour you want.

### Three ways to override, from broadest to narrowest

**1. Retheme every chart:** redefine the tokens. Every chart part that uses that token changes together.

```css
:root {
  --color-terracotta: #2563eb; /* curve and cursor dot */
  --color-ember: #dc2626;      /* threshold, eruptions, hot fill */
  --color-success: #16a34a;    /* calm fill */
}
```

**2. Restyle one chart instance:** wrap it in your own class and scope your rules to that class. The scoped rule is more specific than the default single-class rule, so it wins whatever order the stylesheets load in.

```tsx
<div className="my-forecast">
  <ForecastChart dataset={dataset} threshold={0.7} />
</div>
```

```css
.my-forecast .pwr-line      { stroke: #0f766e; stroke-width: 1.5; stroke-dasharray: 6 2; }
.my-forecast .pwr-area      { fill-opacity: 0.08; }
.my-forecast .pwr-area-hot  { fill: #f59e0b; fill-opacity: 0.45; }
.my-forecast .pwr-threshold { stroke-dasharray: none; stroke-width: 1.5; }
.my-forecast .pwr-eruption-day { fill-opacity: 0; }  /* hide the day bands */
.my-forecast .roc-panel polygon { fill-opacity: 0.08; } /* lighter ROC bands */
```

**3. Inside the Atlas,** change the token values in `styles/tokens.css` (they are shared across the whole site) or the rules in `styles/prediction.css`. Don't put colour literals in components (Frontend Guideline 7). Compare before and after screenshots with `node tests/capture-charts.mjs <dir>`.

Useful properties: `stroke` / `fill` (colour), `stroke-width`, `stroke-dasharray` (dashes; `none` for solid), `stroke-linecap` / `stroke-linejoin`, `fill-opacity` / `stroke-opacity` / `opacity` (transparency), and `display: none` to hide a part.

## 6. Checks

- Inside the Atlas, add the new consumer and run `npm run typecheck`, `npm run lint`, `npm run test -- --run` and `npm run build` from `app/`.
- When you change a chart's look, compare before and after screenshots with `node tests/capture-charts.mjs <dir>`.
- Check the chart at mobile width: the page itself must not scroll horizontally. `ForecastChart` measures its container with `useElementWidth`, so give it a parent with a real width.
