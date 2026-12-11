import {lazy, Suspense, useCallback, useEffect, useState, type FormEvent, type ReactNode} from 'react';
import {AlertCircle, BrainCircuit, Database, FlaskConical, Leaf, Menu, Upload} from 'lucide-react';

const ScientificPlot = lazy(() => import('./ScientificPlot'));
const pages = ['Research Dashboard', 'Dataset Explorer', 'Oil Comparison', 'Model Training',
  'Model Comparison', 'Biodiesel Property Predictor', 'Visualization Lab', 'Reports'] as const;
type Page = typeof pages[number];
type Property = {column: string; name: string; unit: string | null};
type Field = Property & {
  reported: number; workbook_filled: number; missing: number; range: [number, number] | null;
  evaluation_records?: number; publication_groups?: number;
};
type Feature = Property & {
  type: 'category' | 'number'; values?: string[]; median?: number | null; range?: [number, number] | null;
};
type Summary = {
  filename: string; records: number; publication_groups: number; feedstocks: Record<string, number>;
  inferred_publication_records: number; unknown_publication_records: number; primary_sheet: string;
  provenance_sheet: string; limitations: string; fields: Field[]; targets: Property[];
};
type Metric = {
  target: string; model: string; r2: number | null; rmse: number; mae: number; mape_pct: number | null;
  fit_seconds: number; predict_seconds: number; refit_seconds: number; n_records: number;
  n_publications: number; folds: number;
};
type Artifact = {
  target: string; model: string; features: Feature[]; evaluation: Metric; limitations: string;
};
type Status = {target: string; model: string; status: string; reason?: string};
type ModelReport = {models: Status[]; artifacts: Artifact[]; metrics: Metric[]};
type Run = {id: string; name: string};
type TableData = {columns: string[]; rows: Record<string, unknown>[]};
type OilStat = Property & {feedstock: string; n: number; mean: number | null; median: number | null};
type Prediction = {prediction: number; unit: string; warnings: string[]; limitations: string};
type Figure = {data: Plotly.Data[]; layout: Partial<Plotly.Layout>};

const modelNames = ['Mean_Baseline', 'Elastic_Net', 'Random_Forest', 'TabM', 'LimiX'];
const charts = {
  raincloud: 'Raincloud', ridgeline: 'Ridgeline', parallel: 'Parallel coordinates',
  taylor: 'Taylor diagram', radar: 'Model comparison radar', surface: '3D response surface',
  contour: 'Response contour', bland: 'Bland–Altman', predicted: 'Predicted vs actual',
  residual: 'Residual distribution', publication: 'Error by publication', importance: 'Feature importance',
};
type Chart = keyof typeof charts;
const datasetCharts: Chart[] = ['raincloud', 'ridgeline', 'parallel'];
const responseCharts: Chart[] = ['surface', 'contour'];
const multiModelCharts: Chart[] = ['taylor', 'radar'];
const emptyReport: ModelReport = {models: [], artifacts: [], metrics: []};

const modelLabel = (name: string) => name.replace(/_/g, ' ');
const format = (value: number | null | undefined) =>
  value == null ? '—' : Number(value.toPrecision(4)).toLocaleString('en', {maximumFractionDigits: 8});
const display = (p: Property) => p.unit ? `${p.name} (${p.unit})` : p.name;
const url = (path: string, parameters: Record<string, string> = {}) =>
  `/api/${path}?${new URLSearchParams(parameters)}`;

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(typeof payload?.detail === 'string' ? payload.detail : `Request failed (${response.status})`);
  }
  return payload;
}
const post = <T,>(path: string, value: unknown) => request<T>(path, {
  method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(value),
});

function useRemote<T>(path: string | null, onError: (message: string) => void) {
  const [state, setState] = useState<{path: string; data: T} | null>(null);
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    request<T>(path, {signal: controller.signal})
      .then(data => setState({path, data}))
      .catch(error => { if (!controller.signal.aborted) onError(error.message); });
    return () => controller.abort();
  }, [path, onError]);
  return state?.path === path ? state.data : undefined;
}

function Card({children}: {children: ReactNode}) {
  return <section className="card">{children}</section>;
}
function Empty({children}: {children: ReactNode}) {
  return <div className="empty">{children}</div>;
}
function Table({headers, children}: {headers: string[]; children: ReactNode}) {
  return <div className="tablewrap"><table>
    <thead><tr>{headers.map((header, index) => <th scope="col" key={index}>{header}</th>)}</tr></thead>
    <tbody>{children}</tbody>
  </table></div>;
}
function PropertySelect({targets, value, set}: {targets: Property[]; value: string; set: (value: string) => void}) {
  return <label>Fuel property<select value={value} onChange={e => set(e.target.value)}>
    {targets.map(t => <option key={t.column} value={t.column}>{display(t)}</option>)}
  </select></label>;
}

function Dashboard({summary, report}: {summary: Summary; report: ModelReport}) {
  const trained = new Set(report.artifacts.map(item => item.model)).size;
  return <>
    <div className="stats">
      <Card><Database/><span>Workbook records</span><strong>{summary.records}</strong>
        <small>{Object.keys(summary.feedstocks).length} feedstocks</small></Card>
      <Card><FlaskConical/><span>Publication groups</span><strong>{summary.publication_groups}</strong>
        <small>{summary.unknown_publication_records} records without a known source</small></Card>
      <Card><BrainCircuit/><span>Evaluated model types</span><strong>{trained} / 5</strong>
        <small>{report.artifacts.length} fitted property models</small></Card>
    </div>
    <Card><h2>Fuel-property coverage</h2>
      <p>{summary.primary_sheet} supplies the aligned records. {summary.provenance_sheet} supplies the original values and missingness.</p>
      <Table headers={['Property', 'Reported', 'Workbook-filled', 'Evaluation records', 'Publication groups', 'Reported range']}>
        {summary.fields.filter(f => f.evaluation_records !== undefined).map(f =>
          <tr key={f.column}><th scope="row">{display(f)}</th><td>{f.reported}</td>
            <td>{f.workbook_filled}</td><td>{f.evaluation_records}</td><td>{f.publication_groups}</td>
            <td>{f.range?.map(format).join(' to ') ?? '—'}</td></tr>)}
      </Table>
    </Card>
    <Card><h2>Model status</h2><div className="modelgrid">
      {modelNames.map(name => {
        const evaluated = report.artifacts.filter(a => a.model === name).length;
        const failure = report.models.find(m => m.model === name && m.reason);
        const status = failure ? modelLabel(failure.status).toLowerCase() : 'Awaiting evaluation';
        return <div key={name} className="modelcard"><strong>{modelLabel(name)}</strong>
          <span>{evaluated ? `${evaluated} properties evaluated` : status}</span>
          {failure && <small>{failure.reason}</small>}</div>;
      })}
    </div></Card>
  </>;
}

function Explorer({summary, onError, revision}: {
  summary: Summary; onError: (message: string) => void; revision: string;
}) {
  const [oil, setOil] = useState('');
  const [target, setTarget] = useState('BD_Visc');
  const [view, setView] = useState('filled');
  const [measured, setMeasured] = useState(false);
  const query = {feedstock: oil, target, view, measured_only: String(measured), workbook: revision};
  const data = useRemote<TableData>(url('records', query), onError);
  const columns = ['excel_row_in_raw', 'oil_type', 'source_id', 'src_inferred',
    'WCO_Dens', 'WCO_Visc', 'FFA_AN', 'T', 't', 'MeOH', 'Cat', target, 'target_provenance'];
  const labels = ['Record ID', 'Feedstock', 'Source', 'Source inferred',
    ...columns.slice(4, -1).map(c => summary.fields.find(f => f.column === c)?.name ?? c), 'Target provenance'];
  return <Card>
    <div className="headingrow"><h2>Workbook records</h2>
      <a className="secondary" href={url('records', {...query, download: 'true'})}>Export filtered CSV</a></div>
    <div className="controls">
      <label>Feedstock<select value={oil} onChange={e => setOil(e.target.value)}>
        <option value="">All feedstocks</option>{Object.keys(summary.feedstocks).map(o => <option key={o}>{o}</option>)}
      </select></label>
      <PropertySelect targets={summary.targets} value={target} set={setTarget}/>
      <label>Worksheet view<select value={view} onChange={e => setView(e.target.value)}>
        <option value="filled">{summary.primary_sheet}</option>
        <option value="reported">Reported values only</option>
      </select></label>
    </div>
    <label className="checkbox"><input type="checkbox" checked={measured}
      onChange={e => setMeasured(e.target.checked)}/> Require a reported target</label>
    {data?.rows.length ? <>
      <p>{data.rows.length} matching records</p>
      <Table headers={labels}>{data.rows.map(row =>
        <tr key={String(row.excel_row_in_raw)}>{columns.map(c => <td key={c}>{String(row[c] ?? '—')}</td>)}</tr>
      )}</Table>
    </> : <Empty>{data ? 'No records match these filters.' : 'Loading records…'}</Empty>}
  </Card>;
}

function OilComparison({summary, onError}: {summary: Summary; onError: (message: string) => void}) {
  const oils = Object.keys(summary.feedstocks);
  const [first, setFirst] = useState(oils[0] ?? '');
  const [second, setSecond] = useState(oils[1] ?? oils[0] ?? '');
  const stats = useRemote<OilStat[]>(url('oils', {a: first, b: second}), onError);
  const byColumn = stats?.slice(0, stats.length / 2);
  return <Card><h2>Feedstock comparison</h2>
    <p>Compare reported measurements across the full workbook. Each cell gives the median, mean, and number of observed records.</p>
    <div className="controls">{[[first, setFirst], [second, setSecond]].map(([oil, set], index) =>
      <label key={index}>Feedstock {index + 1}<select value={oil as string}
        onChange={e => (set as (v: string) => void)(e.target.value)}>
        {oils.map(o => <option key={o}>{o}</option>)}
      </select></label>)}
    </div>
    {stats && <Table headers={['Property', first, second]}>
      {byColumn?.map(a => {
        const b = stats.find(s => s.column === a.column && s.feedstock === second);
        return <tr key={a.column}><th scope="row">{display(a)}</th>
          {[a, b].map((v, index) => <td key={index}>{v?.n ?
            `${format(v.median)} median · ${format(v.mean)} mean · n=${v.n}` : 'No observations'}</td>)}</tr>;
      })}
    </Table>}
  </Card>;
}

function Training({summary, onError, onComplete}: {
  summary: Summary; onError: (message: string) => void; onComplete: (run: string) => void;
}) {
  const [targets, setTargets] = useState(summary.targets.map(t => t.column));
  const [models, setModels] = useState(modelNames);
  const [folds, setFolds] = useState(5);
  const [epochs, setEpochs] = useState(120);
  const [seed, setSeed] = useState(42);
  const [run, setRun] = useState('');
  const [status, setStatus] = useState('');
  const [log, setLog] = useState<Status[]>([]);
  const running = status === 'RUNNING' || status === 'STARTING';

  useEffect(() => {
    if (!run || status !== 'RUNNING') return;
    const controller = new AbortController();
    const interval = window.setInterval(async () => {
      try {
        const result = await request<{state: string; models?: Status[]; log?: string}>(
          url(`train/${run}`), {signal: controller.signal},
        );
        if (result.state !== 'RUNNING' && !controller.signal.aborted) {
          setStatus(result.state);
          setLog((result.models ?? []).filter(item => item.status !== 'NOT_TRAINED'));
          if (result.state === 'COMPLETED') onComplete(run);
          if (result.log) onError(result.log);
        }
      } catch (error) {
        if (!controller.signal.aborted) onError((error as Error).message);
      }
    }, 1800);
    return () => { window.clearInterval(interval); controller.abort(); };
  }, [run, status, onComplete, onError]);

  async function train(event: FormEvent) {
    event.preventDefault();
    setStatus('STARTING');
    setLog([]);
    try {
      const response = await post<{run: string}>(url('train'), {targets, models, folds, tabm_epochs: epochs, seed});
      setRun(response.run);
      setStatus('RUNNING');
    } catch (error) {
      setStatus('');
      onError((error as Error).message);
    }
  }

  function choices(options: {id: string; label: string}[], selected: string[], set: (list: string[]) => void) {
    return <div className="checkgrid">{options.map(o => <label key={o.id}>
      <input type="checkbox" checked={selected.includes(o.id)} disabled={running}
        onChange={e => set(e.target.checked ? [...selected, o.id] : selected.filter(v => v !== o.id))}/>{o.label}
    </label>)}</div>;
  }
  return <Card><h2>Run publication-held-out evaluation</h2>
    <p>Targets come from workbook-reported values. Validation keeps each source publication in a single fold.</p>
    <form onSubmit={train}>
      <h3>Fuel properties</h3>
      {choices(summary.targets.map(t => ({id: t.column, label: t.name})), targets, setTargets)}
      <h3>Models</h3>
      {choices(modelNames.map(m => ({id: m, label: modelLabel(m)})), models, setModels)}
      <div className="controls">
        <label>Publication folds<input type="number" min={2} max={10} value={folds} required
          onChange={e => setFolds(e.target.valueAsNumber)} disabled={running}/></label>
        <label>Maximum TabM epochs<input type="number" min={1} max={500} value={epochs} required
          onChange={e => setEpochs(e.target.valueAsNumber)} disabled={running}/></label>
        <label>Random seed<input type="number" min={0} max={4294967295} value={seed} required
          onChange={e => setSeed(e.target.valueAsNumber)} disabled={running}/></label>
      </div>
      <button className="primary" disabled={running || !targets.length || !models.length}>
        {running ? 'Training…' : 'Start training'}
      </button>
      {status && <span className="runstatus" role="status">{modelLabel(status)}</span>}
    </form>
    {!!log.length && <Table headers={['Property', 'Model', 'Status', 'Details']}>
      {log.map(s => <tr key={s.target + s.model}><td>{s.target}</td><td>{modelLabel(s.model)}</td>
        <td>{modelLabel(s.status)}</td><td className="wrapped">{s.reason ?? 'Artifact and evaluation saved'}</td></tr>)}
    </Table>}
  </Card>;
}

function Comparison({summary, report}: {summary: Summary; report: ModelReport}) {
  const [target, setTarget] = useState('BD_Visc');
  const metrics = report.metrics.filter(m => m.target === target).sort((a, b) => a.rmse - b.rmse);
  const status = report.models.filter(m => m.target === target && m.status !== 'TRAINED');
  return <Card><h2>Held-out publication metrics</h2>
    <div className="controls"><PropertySelect targets={summary.targets} value={target} set={setTarget}/></div>
    {metrics.length ? <Table headers={['Model', 'R²', 'RMSE', 'MAE', 'MAPE %', 'Fold fit (s)', 'Fold prediction (s)',
      'Refit (s)', 'Records', 'Publications', 'Folds']}>
      {metrics.map(m => <tr key={m.model}><th scope="row">{modelLabel(m.model)}</th>
        {[m.r2, m.rmse, m.mae, m.mape_pct, m.fit_seconds, m.predict_seconds,
          m.refit_seconds, m.n_records, m.n_publications, m.folds].map((n, i) => <td key={i}>{format(n)}</td>)}</tr>)}
    </Table> : <Empty>No held-out metrics for this property in the selected run.</Empty>}
    {!!status.length && <Table headers={['Model', 'Status', 'Details']}>
      {status.map(m => <tr key={m.model}><td>{modelLabel(m.model)}</td><td>{modelLabel(m.status)}</td>
        <td className="wrapped">{m.reason ?? '—'}</td></tr>)}
    </Table>}
  </Card>;
}

function Predictor({summary, report, run, onError}: {
  summary: Summary; report: ModelReport; run: string; onError: (message: string) => void;
}) {
  const [target, setTarget] = useState('BD_Visc');
  const [choice, setChoice] = useState('TabM');
  const available = report.artifacts.filter(m => m.target === target);
  const model = available.find(m => m.model === choice) ?? available[0];
  return <Card><h2>Predict a biodiesel fuel property</h2><div className="controls">
    <PropertySelect targets={summary.targets} value={target} set={setTarget}/>
    <label>Trained model<select value={model?.model ?? ''} disabled={!model}
      onChange={e => setChoice(e.target.value)}>
      {!model && <option value="">No artifact available</option>}
      {available.map(m => <option key={m.model} value={m.model}>{modelLabel(m.model)}</option>)}
    </select></label>
  </div>
    {model ? <PredictionForm key={run + target + model.model} model={model} run={run} onError={onError}/>
      : <Empty>Evaluate and save a model for this property to enable predictions.</Empty>}
  </Card>;
}

function PredictionForm({model, run, onError}: {
  model: Artifact; run: string; onError: (message: string) => void;
}) {
  const [inputs, setInputs] = useState<Record<string, string>>({});
  const [result, setResult] = useState<Prediction>();
  const [busy, setBusy] = useState(false);
  async function predict(event: FormEvent) {
    event.preventDefault();
    setResult(undefined);
    setBusy(true);
    try {
      setResult(await post<Prediction>(url('predict'), {model: model.model, target: model.target, run, inputs}));
    } catch (error) { onError((error as Error).message); }
    finally { setBusy(false); }
  }
  return <form onSubmit={predict}>
    <p>Held-out RMSE {format(model.evaluation.rmse)} across {model.evaluation.n_publications} publication groups.</p>
    {model.model === 'Mean_Baseline' && <p>The mean baseline returns the same fitted mean for every experiment.</p>}
    <div className="controls featuregrid">{model.features.map(f => {
      const value = inputs[f.column] ?? '';
      const set = (v: string) => { setInputs(old => ({...old, [f.column]: v})); setResult(undefined); };
      return <label key={f.column}>{display(f)}
        {f.type === 'category' ? <select value={value} onChange={e => set(e.target.value)} disabled={busy}>
          <option value="">Select a feedstock</option>{f.values?.map(v => <option key={v}>{v}</option>)}
        </select> : <input type="number" step="any" value={value} onChange={e => set(e.target.value)} disabled={busy}
          placeholder={f.range ? `Observed ${f.range.map(format).join(' to ')}` : 'No training observations'}/>}
      </label>;
    })}</div>
    <button className="primary" disabled={busy || !Object.values(inputs).some(Boolean)}>
      {busy ? 'Predicting…' : 'Predict property'}
    </button>
    {result && <div className="prediction" role="status">
      <span>Estimated value</span><strong>{format(result.prediction)} {result.unit}</strong>
      {!!result.warnings.length && <ul>{result.warnings.map(w => <li key={w}>{w}</li>)}</ul>}
      <p>{result.limitations}</p>
    </div>}
  </form>;
}

function Lab({summary, report, run, onError}: {
  summary: Summary; report: ModelReport; run: string; onError: (message: string) => void;
}) {
  const [kind, setKind] = useState<Chart>('raincloud');
  const [target, setTarget] = useState('BD_Visc');
  const [oil, setOil] = useState('');
  const [choice, setChoice] = useState('TabM');
  const [x, setX] = useState('T');
  const [y, setY] = useState('t');
  const [fields, setFields] = useState(['T', 'MeOH', 'BD_Visc']);
  const [busy, setBusy] = useState(false);
  const [rendered, setRendered] = useState<{key: string; fig: Figure}>();
  const isDataset = datasetCharts.includes(kind);
  const isResponse = responseCharts.includes(kind);
  const isMulti = multiModelCharts.includes(kind);
  const available = report.artifacts.filter(m => m.target === target);
  const candidates = kind === 'importance'
    ? available.filter(m => ['Elastic_Net', 'Random_Forest'].includes(m.model)) : available;
  const model = candidates.find(m => m.model === choice) ?? candidates[0];
  const parameters = {kind, target, model: model?.model ?? '', run, feedstock: oil, x, y, fields: fields.join(',')};
  const query = url('chart', parameters);
  const enabled = isDataset || (kind === 'radar' ? available.length >= 2 : Boolean(model));
  const image = rendered?.key === query ? rendered.fig : undefined;
  const numericInputs = model?.features.filter(f => f.type === 'number') ?? [];
  async function draw() {
    setBusy(true);
    setRendered(undefined);
    try { setRendered({key: query, fig: await request<Figure>(query)}); }
    catch (error) { onError((error as Error).message); }
    finally { setBusy(false); }
  }
  return <Card><h2>Scientific plots</h2>
    <div className="controls"><label>Visualization<select value={kind} onChange={e => setKind(e.target.value as Chart)}>
      {Object.entries(charts).map(([id, name]) => <option value={id} key={id}>{name}</option>)}
    </select></label>
      <PropertySelect targets={summary.targets} value={target} set={setTarget}/>
      {isDataset && <label>Feedstock<select value={oil} onChange={e => setOil(e.target.value)}>
        <option value="">All feedstocks</option>{Object.keys(summary.feedstocks).map(o => <option key={o}>{o}</option>)}
      </select></label>}
      {!isDataset && !isMulti && <label>Model<select value={model?.model ?? ''} disabled={!candidates.length}
        onChange={e => setChoice(e.target.value)}>
        {!candidates.length && <option value="">No eligible model</option>}
        {candidates.map(m => <option key={m.model} value={m.model}>{modelLabel(m.model)}</option>)}
      </select></label>}
    </div>
    {kind === 'parallel' && <details open><summary>Parallel coordinates fields</summary>
      <div className="checkgrid">{summary.fields.filter(f => f.unit).map(f => <label key={f.column}>
        <input type="checkbox" checked={fields.includes(f.column)} onChange={e =>
          setFields(e.target.checked ? [...fields, f.column] : fields.filter(c => c !== f.column))}/>{f.name}
      </label>)}</div></details>}
    {isResponse && !!numericInputs.length && <div className="controls">
      <label>Horizontal axis<select value={x} onChange={e => setX(e.target.value)}>
        {numericInputs.map(f => <option key={f.column} value={f.column}>{display(f)}</option>)}
      </select></label>
      <label>Vertical axis<select value={y} onChange={e => setY(e.target.value)}>
        {numericInputs.map(f => <option key={f.column} value={f.column}>{display(f)}</option>)}
      </select></label></div>}
    {enabled ? <button className="primary" onClick={draw}
      disabled={busy || (kind === 'parallel' && fields.length < 2) || (isResponse && x === y)}>
      {busy ? 'Drawing…' : 'Generate plot'}
    </button> : <Empty>This plot needs compatible evaluation outputs for the selected property.</Empty>}
    {image && <><div className="plotframe">
      <Suspense fallback={<Empty>Loading interactive plot?</Empty>}>
        <ScientificPlot data={image.data} layout={image.layout}/>
      </Suspense>
    </div><div className="exports">{['html', 'png', 'svg'].map(format =>
      <a key={format} className="secondary" href={url('chart', {...parameters, format})}>Export {format.toUpperCase()}</a>
    )}</div></>}
  </Card>;
}

function Reports({run, available}: {run: string; available: boolean}) {
  const reports: [string, string][] = [
    ['metrics.csv', 'Evaluation metrics'], ['out_of_fold_predictions.csv', 'Held-out predictions'],
    ['feature_importance.csv', 'Feature importance'], ['status.json', 'Training status'],
    ['registry.json', 'Model metadata'], ['research_report.zip', 'Research report ZIP'],
  ];
  return <Card><h2>Download research outputs</h2>
    <div className="exports">
      <a className="secondary" href={url('reports/dataset_report.json')}>Dataset audit</a>
      <a className="secondary" href={url('records', {download: 'true'})}>Reported records CSV</a>
      {available && reports.map(([file, title]) =>
        <a key={file} className="secondary" href={url(`reports/${file}`, {run})}>{title}</a>)}
    </div>
    {available && <p>The report ZIP includes the dataset audit, evaluation files, and any charts exported for this run.
      Open Visualization Lab to export other charts.</p>}
  </Card>;
}

export default function App() {
  const [page, setPage] = useState<Page>('Research Dashboard');
  const [revision, setRevision] = useState(0);
  const [run, setRun] = useState('default');
  const [runRevision, setRunRevision] = useState(0);
  const [error, setError] = useState('');
  const [mobile, setMobile] = useState(false);
  const [uploading, setUploading] = useState(false);
  const query = {revision: String(revision)};
  const summary = useRemote<Summary>(url('summary', query), setError);
  const runs = useRemote<Run[]>(url('runs', {...query, training: String(runRevision)}), setError);
  const report = useRemote<ModelReport>(url('models', {...query, run, training: String(runRevision)}), setError) ?? emptyReport;

  const complete = useCallback((id: string) => {
    setRun(id);
    setRunRevision(old => old + 1);
  }, []);

  async function upload(file: File) {
    setUploading(true);
    setError('');
    const body = new FormData();
    body.append('file', file);
    try {
      await request<Summary>(url('upload'), {method: 'POST', body});
      setRun('default');
      setRevision(old => old + 1);
      setPage('Research Dashboard');
    } catch (error) { setError((error as Error).message); }
    finally { setUploading(false); }
  }

  return <div className="app">
    <aside className={'sidebar ' + (mobile ? 'visible' : '')}>
      <div className="brand"><span className="brandicon"><Leaf size={22}/></span>
        <span>Biodiesel<br/><strong>Intelligence</strong></span></div>
      <nav aria-label="Research sections">{pages.map(p => <button key={p}
        aria-current={page === p ? 'page' : undefined} className={'navitem ' + (page === p ? 'active' : '')}
        onClick={() => { setPage(p); setMobile(false); setError(''); }}>{p}</button>)}</nav>
      <div className="sidebarbottom"><span className="statusdot"/>Publication-held-out research</div>
    </aside>
    <main className="main">
      <header>
        <button className="mobiletoggle" aria-label="Toggle navigation" onClick={() => setMobile(!mobile)}><Menu/></button>
        <div><h1>{page}</h1>{summary && <div className="workbookname">{summary.filename}</div>}</div>
        <div className="headeractions">
          {!!runs?.length && <label className="runselect">Results<select value={run} onChange={e => setRun(e.target.value)}>
            {runs.map(r => <option value={r.id} key={r.id}>{r.name}</option>)}
          </select></label>}
          <label className="upload"><Upload size={16}/>{uploading ? 'Validating…' : 'Upload workbook'}
            <input type="file" accept=".xlsx" disabled={uploading} onChange={e => {
              const file = e.target.files?.[0];
              if (file) void upload(file);
              e.target.value = '';
            }}/>
          </label>
        </div>
      </header>
      <div className="content">
        {summary && <div className="notice"><AlertCircle size={18}/><span>{summary.limitations}</span></div>}
        {error && <div className="error" role="alert">{error} <button onClick={() => setError('')}>Dismiss</button></div>}
        {summary ? <>
          {page === 'Research Dashboard' && <Dashboard summary={summary} report={report}/>}
          {page === 'Dataset Explorer' && <Explorer summary={summary} onError={setError} revision={String(revision)}/>}
          {page === 'Oil Comparison' && <OilComparison summary={summary} onError={setError}/>}
          <div hidden={page !== 'Model Training'}><Training summary={summary} onError={setError} onComplete={complete}/></div>
          {page === 'Model Comparison' && <Comparison summary={summary} report={report}/>}
          {page === 'Biodiesel Property Predictor' && <Predictor summary={summary} report={report} run={run} onError={setError}/>}
          {page === 'Visualization Lab' && <Lab summary={summary} report={report} run={run} onError={setError}/>}
          {page === 'Reports' && <Reports run={run} available={Boolean(runs?.some(r => r.id === run))}/>}
        </> : <Empty>{error ? 'Workbook data unavailable.' : 'Loading workbook…'}</Empty>}
      </div>
      {report.artifacts.some(a => a.model === 'LimiX') && <footer>
        Built with StableAI LimiX · <a href="https://huggingface.co/stable-ai/LimiX-2M/blob/main/LICENSE.txt">License</a>
      </footer>}
    </main>
  </div>;
}
