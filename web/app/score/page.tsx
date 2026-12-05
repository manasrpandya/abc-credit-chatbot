"use client";

import { useState } from "react";

type Metrics = {
  rows: number; accuracy: number; precision: number; recall: number; f1: number; auc: number | null;
  rows_without_label: number;
  confusion: Record<string, number>;
};

type Summary = {
  rows: number; declined: number; approved: number; declined_share: number; mean_probability: number;
  rows_with_missing_answers: number; unseen_vehicle_rows: number; missing_columns: string[];
  ignored_columns: string[]; threshold: number; model: string; model_version: string; seconds: number;
  metrics?: Metrics;
};

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const count = (v: number) => v.toLocaleString("en-IN");

function download(text: string, name: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function ScoreFile() {
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [name, setName] = useState("");
  const [result, setResult] = useState<{ summary: Summary; csv: string } | null>(null);

  async function send(file: File) {
    setBusy(true);
    setProblem("");
    setResult(null);
    setName(file.name);
    try {
      const res = await fetch("/api/score", { method: "POST", headers: { "Content-Type": "text/csv" }, body: file });
      const data = await res.json().catch(() => null);
      if (!res.ok) throw new Error(data?.detail || "The file couldn't be scored.");
      setResult(data);
    } catch (err) {
      setProblem(err instanceof Error ? err.message : "The file couldn't be scored.");
    }
    setBusy(false);
  }

  const s = result?.summary;
  const m = s?.metrics;
  const outName = name.replace(/\.[^.]+$/, "") + "_predictions.csv";
  const preview = result ? result.csv.trim().split("\n").slice(1, 9).map((l) => l.split(",")) : [];

  return (
    <main className="page short">
      <h1>Score a file</h1>
      <p>
        Upload a csv in the same layout as the training data, one application per row. You get back a csv with
        <strong> ID, P(DECLINED)</strong> and <strong>Decision</strong> for every row, in the same order. Columns can be
        in any order, blank cells and models we haven&apos;t seen are fine, and extra columns are ignored. If the file has
        a Decision column, we also show how the predictions compare with it.
      </p>

      <label className={`drop${busy ? " busy" : ""}`}>
        <input type="file" accept=".csv,text/csv" disabled={busy}
               onChange={(e) => { const f = e.target.files?.[0]; if (f) send(f); e.target.value = ""; }} />
        <span>{busy ? `Scoring ${name}...` : "Choose a csv file"}</span>
      </label>
      {problem && <p className="error-line">{problem}</p>}

      {s && result && (
        <>
          <div className="big-numbers">
            <div><strong>{count(s.rows)}</strong><span>rows scored</span></div>
            <div><strong>{count(s.declined)}</strong><span>predicted declined ({pct(s.declined_share)})</span></div>
            <div><strong>{s.seconds}s</strong><span>to score</span></div>
          </div>
          <p>
            <button className="primary" onClick={() => download(result.csv, outName)}>Download {outName}</button>
          </p>

          {m && (
            <>
              <h2>Against the Decision column</h2>
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>AUC</th></tr></thead>
                  <tbody><tr>
                    <td>{pct(m.accuracy)}</td><td>{pct(m.precision)}</td><td>{pct(m.recall)}</td>
                    <td>{m.f1.toFixed(3)}</td><td>{m.auc === null ? "n/a" : m.auc.toFixed(3)}</td>
                  </tr></tbody>
                </table>
              </div>
              <div className="table-wrap">
                <table>
                  <thead><tr><th></th><th className="num">Predicted declined</th><th className="num">Predicted approved</th></tr></thead>
                  <tbody>
                    <tr><td>Actually declined</td><td className="num">{count(m.confusion.declined_and_predicted_declined)}</td>
                      <td className="num">{count(m.confusion.declined_but_predicted_approved)}</td></tr>
                    <tr><td>Actually approved</td><td className="num">{count(m.confusion.approved_but_predicted_declined)}</td>
                      <td className="num">{count(m.confusion.approved_and_predicted_approved)}</td></tr>
                  </tbody>
                </table>
              </div>
              <p className="aside">
                Precision, recall and F1 are for DECLINED. {count(m.rows)} rows had a label
                {m.rows_without_label > 0 ? `, ${count(m.rows_without_label)} didn't and are left out of these numbers` : ""}.
              </p>
            </>
          )}

          <h2>About the file</h2>
          <ul className="file-notes">
            <li>Model: {s.model}, version {s.model_version}, declined at {pct(s.threshold)} or above.</li>
            <li>Average chance of decline: {pct(s.mean_probability)}.</li>
            {s.missing_columns.length > 0 && <li>Missing columns, treated as blank: {s.missing_columns.join(", ")}.</li>}
            {s.ignored_columns.length > 0 && <li>Columns ignored: {s.ignored_columns.join(", ")}.</li>}
            {s.rows_with_missing_answers > 0 && (
              <li>{count(s.rows_with_missing_answers)} rows were missing a whole answer, such as the age or the loan
                amount, and were scored by the model trained for partial answers.</li>
            )}
            {s.unseen_vehicle_rows > 0 && <li>{count(s.unseen_vehicle_rows)} rows name a vehicle that isn&apos;t in the training data.</li>}
          </ul>

          <h2>First rows</h2>
          <div className="table-wrap">
            <table>
              <thead><tr><th>ID</th><th className="num">P(DECLINED)</th><th>Decision</th></tr></thead>
              <tbody>
                {preview.map((r, i) => <tr key={i}><td>{r[0]}</td><td className="num">{r[1]}</td><td>{r[2]}</td></tr>)}
              </tbody>
            </table>
          </div>
        </>
      )}

      <h2>From a script</h2>
      <p>The same scoring is at <strong>POST /api/score</strong>, with the csv as the request body:</p>
      <pre className="code">curl --data-binary @test.csv &quot;http://127.0.0.1:8000/api/score?format=csv&quot; -o predictions.csv</pre>
      <p>Or without the server: <strong>python -m pipeline.predict test.csv predictions.csv</strong>.</p>
      <p className="aside">The file isn&apos;t stored. The audit log keeps only the row count, the share declined and the metrics.</p>
    </main>
  );
}
