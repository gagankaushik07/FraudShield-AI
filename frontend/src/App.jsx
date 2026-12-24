import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";
import ReactECharts from "echarts-for-react";
import { motion } from "framer-motion";
import cytoscape from "cytoscape";
import {
  Activity,
  AlertTriangle,
  ArrowDownRight,
  ArrowLeftRight,
  ArrowUpRight,
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock3,
  Cpu,
  Database,
  Gauge,
  LayoutDashboard,
  Menu,
  Network,
  RefreshCw,
  Search,
  Shield,
  ShieldAlert,
  SlidersHorizontal,
  Target,
  X,
  Zap,
} from "lucide-react";
import "./App.css";

const api = axios.create({ baseURL: "/" });

const NAVIGATION = [
  { id: "overview", label: "Overview", icon: LayoutDashboard, group: "MONITOR" },
  { id: "transactions", label: "Transactions", icon: ArrowLeftRight, group: "MONITOR" },
  { id: "explainability", label: "Explainability", icon: Brain, group: "INTELLIGENCE" },
  { id: "graph", label: "Graph intelligence", icon: Network, group: "INTELLIGENCE" },
  { id: "model", label: "Model & evaluation", icon: Cpu, group: "SYSTEM" },
];

const PAGE_META = {
  overview: {
    title: "Fraud intelligence overview",
    subtitle: "A consolidated view of the final held-out evaluation.",
  },
  transactions: {
    title: "Transaction monitoring",
    subtitle: "Inspect model predictions from the held-out test dataset.",
  },
  explainability: {
    title: "Model explainability",
    subtitle: "Understand the features influencing XGBoost fraud scores.",
  },
  graph: {
    title: "Graph intelligence",
    subtitle: "Temporal transaction-network research and model status.",
  },
  model: {
    title: "Model & evaluation",
    subtitle: "Model configuration, calibration and final evaluation policy.",
  },
};

function number(value, digits = 0) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return "—";
  return parsed.toLocaleString("en-IN", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });
}

function percent(value, digits = 2) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return "—";
  return `${(parsed * 100).toFixed(digits)}%`;
}

function probability(value) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return "—";
  return `${(parsed * 100).toFixed(3)}%`;
}

function riskClass(value) {
  const parsed = Number(value);
  if (parsed >= 0.8) return "risk-high";
  if (parsed >= 0.3937314151) return "risk-elevated";
  return "risk-low";
}

function Panel({ title, subtitle, action, children, className = "" }) {
  return (
    <section className={`panel ${className}`}>
      <div className="panel-heading">
        <div>
          <h3>{title}</h3>
          {subtitle && <p>{subtitle}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}

function MetricCard({ icon: Icon, label, value, detail, accent = "cyan" }) {
  return (
    <motion.div
      className={`metric-card accent-${accent}`}
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
    >
      <div className="metric-top">
        <span className="metric-label">{label}</span>
        <span className="metric-icon"><Icon size={18} /></span>
      </div>
      <div className="metric-value">{value}</div>
      <div className="metric-detail">{detail}</div>
    </motion.div>
  );
}

function EmptyState({ title, detail }) {
  return (
    <div className="empty-state">
      <Database size={25} />
      <strong>{title}</strong>
      <span>{detail}</span>
    </div>
  );
}

function OverviewPage({ overview, model, shap, navigate }) {
  const metrics = overview?.test_metrics || {};
  const operating = metrics.primary_frozen_operating_point || {};
  const calibrated = metrics.platt_calibrated || {};
  const prevalence = metrics.fraud_prevalence;
  const bins = calibrated.reliability_bins || [];

  const reliabilityOption = useMemo(() => ({
    backgroundColor: "transparent",
    tooltip: { trigger: "axis" },
    legend: {
      top: 0,
      right: 4,
      textStyle: { color: "#94a3b8", fontSize: 11 },
    },
    grid: { left: 48, right: 18, top: 38, bottom: 36 },
    xAxis: {
      type: "category",
      data: bins.map((_, index) => `Bin ${index + 1}`),
      axisLine: { lineStyle: { color: "#263449" } },
      axisLabel: { color: "#8190a7", fontSize: 10 },
      axisTick: { show: false },
    },
    yAxis: {
      type: "value",
      name: "Fraud rate (%)",
      nameTextStyle: { color: "#8190a7", fontSize: 10 },
      axisLabel: {
        color: "#8190a7",
        fontSize: 10,
        formatter: "{value}%",
      },
      splitLine: { lineStyle: { color: "#1b293b", type: "dashed" } },
    },
    series: [
      {
        name: "Mean prediction",
        type: "line",
        smooth: true,
        symbol: "circle",
        symbolSize: 5,
        data: bins.map((bin) => Number(bin.mean_prediction || 0) * 100),
        lineStyle: { width: 2, color: "#27c7e7" },
        itemStyle: { color: "#27c7e7" },
      },
      {
        name: "Observed fraud rate",
        type: "line",
        smooth: true,
        symbol: "circle",
        symbolSize: 5,
        data: bins.map((bin) => Number(bin.observed_fraud_rate || 0) * 100),
        lineStyle: { width: 2, color: "#a78bfa" },
        itemStyle: { color: "#a78bfa" },
      },
    ],
  }), [bins]);

  const classOption = useMemo(() => ({
    backgroundColor: "transparent",
    tooltip: { trigger: "item", formatter: "{b}: {c} ({d}%)" },
    legend: {
      bottom: 0,
      left: "center",
      textStyle: { color: "#94a3b8", fontSize: 11 },
      itemWidth: 9,
      itemHeight: 9,
    },
    series: [{
      type: "pie",
      radius: ["59%", "78%"],
      center: ["50%", "43%"],
      avoidLabelOverlap: true,
      label: { show: false },
      data: [
        { value: metrics.fraud_cases || 0, name: "Fraud", itemStyle: { color: "#f05d76" } },
        { value: metrics.legitimate_cases || 0, name: "Legitimate", itemStyle: { color: "#26c6a3" } },
      ],
    }],
  }), [metrics.fraud_cases, metrics.legitimate_cases]);

  return (
    <div className="page-content">
      <div className="page-intro">
        <div>
          <div className="eyebrow"><span className="eyebrow-dot" /> FINAL HELD-OUT TEST</div>
          <h2>Detection control center</h2>
          <p>Monitoring results from the selected XGBoost model and frozen decision policy.</p>
        </div>
        <button className="button-secondary" onClick={() => navigate("model")}>
          Model details <ChevronRight size={15} />
        </button>
      </div>

      <div className="metric-grid">
        <MetricCard
          icon={Database}
          label="Transactions evaluated"
          value={number(metrics.test_rows)}
          detail="Final test dataset"
          accent="cyan"
        />
        <MetricCard
          icon={ShieldAlert}
          label="Known fraud cases"
          value={number(metrics.fraud_cases)}
          detail={`Prevalence ${percent(prevalence)}`}
          accent="rose"
        />
        <MetricCard
          icon={Target}
          label="Precision"
          value={percent(operating.precision)}
          detail={`${number(operating.true_positives)} true alerts`}
          accent="violet"
        />
        <MetricCard
          icon={Activity}
          label="Recall"
          value={percent(operating.recall)}
          detail={`${number(operating.false_negatives)} missed fraud cases`}
          accent="amber"
        />
      </div>

      <div className="content-grid content-grid-main">
        <Panel
          title="Calibration reliability"
          subtitle="Predicted probability versus observed fraud rate across 15 test-set bins."
          action={<span className="panel-tag">15 BINS</span>}
        >
          {bins.length > 0 ? (
            <ReactECharts
              option={reliabilityOption}
              style={{ height: 285, width: "100%" }}
              notMerge
            />
          ) : (
            <EmptyState title="No reliability data" detail="The API did not return calibration bins." />
          )}
          <div className="chart-footnote">
            <span><i className="legend-dot cyan" /> Mean prediction</span>
            <span><i className="legend-dot violet" /> Observed fraud rate</span>
          </div>
        </Panel>

        <Panel
          title="Test-set composition"
          subtitle="Ground-truth class distribution."
          action={<span className="panel-tag">955,744 ROWS</span>}
        >
          <div className="donut-wrap">
            {metrics.test_rows ? (
              <>
                <ReactECharts option={classOption} style={{ height: 235, width: "100%" }} notMerge />
                <div className="donut-center">
                  <strong>{percent(prevalence)}</strong>
                  <span>fraud prevalence</span>
                </div>
              </>
            ) : (
              <EmptyState title="No dataset metrics" detail="Waiting for the evaluation API." />
            )}
          </div>
          <div className="class-legend">
            <div><span className="legend-dot rose" /> Fraud <strong>{number(metrics.fraud_cases)}</strong></div>
            <div><span className="legend-dot green" /> Legitimate <strong>{number(metrics.legitimate_cases)}</strong></div>
          </div>
        </Panel>
      </div>

      <div className="content-grid content-grid-lower">
        <Panel title="Frozen operating point" subtitle="Threshold selected on validation steps 351–377, before test evaluation.">
          <div className="threshold-row">
            <div>
              <span className="small-label">Decision threshold</span>
              <strong className="threshold-value">{Number(operating.threshold ?? model?.threshold_policy?.threshold).toFixed(6)}</strong>
            </div>
            <span className="status-chip status-frozen"><CheckCircle2 size={13} /> FROZEN</span>
          </div>
          <div className="operating-grid">
            <div><span>F1 score</span><strong>{percent(operating.f1)}</strong></div>
            <div><span>True positives</span><strong>{number(operating.true_positives)}</strong></div>
            <div><span>False positives</span><strong>{number(operating.false_positives)}</strong></div>
            <div><span>True negatives</span><strong>{number(operating.true_negatives)}</strong></div>
            <div><span>False negatives</span><strong>{number(operating.false_negatives)}</strong></div>
            <div><span>PR-AUC</span><strong>{Number(calibrated.average_precision_pr_auc || 0).toFixed(4)}</strong></div>
          </div>
        </Panel>

        <Panel title="Model performance" subtitle="Final test metrics for the selected model.">
          <div className="performance-item">
            <div><span>ROC-AUC</span><strong>{Number(calibrated.roc_auc || 0).toFixed(5)}</strong></div>
            <div className="performance-track"><i style={{ width: `${(calibrated.roc_auc || 0) * 100}%` }} /></div>
          </div>
          <div className="performance-item">
            <div><span>PR-AUC</span><strong>{Number(calibrated.average_precision_pr_auc || 0).toFixed(5)}</strong></div>
            <div className="performance-track"><i className="violet-fill" style={{ width: `${(calibrated.average_precision_pr_auc || 0) * 100}%` }} /></div>
          </div>
          <div className="performance-item">
            <div><span>Brier score</span><strong>{Number(calibrated.brier_score || 0).toFixed(6)}</strong></div>
            <div className="performance-track"><i className="green-fill" style={{ width: `${Math.min((1 - (calibrated.brier_score || 0)) * 100, 100)}%` }} /></div>
          </div>
          <div className="model-mini-footer">
            <span><Cpu size={14} /> XGBoost eta 0.05</span>
            <span>{model?.boosted_rounds || 175} boosted rounds</span>
          </div>
        </Panel>
      </div>

      <div className="notice-bar">
        <AlertTriangle size={17} />
        <div>
          <strong>Distribution shift detected</strong>
          <span>
            Test fraud prevalence is {percent(prevalence)}, substantially higher than the validation prevalence.
            Calibration and operating performance may change under prevalence or concept drift.
          </span>
        </div>
      </div>
    </div>
  );
}

function TransactionsPage({ rows, loading, filters, setFilters, onApply, onSelect }) {
  return (
    <div className="page-content">
      <div className="page-intro">
        <div>
          <div className="eyebrow"><span className="eyebrow-dot" /> RETROSPECTIVE TEST RECORDS</div>
          <h2>Transaction explorer</h2>
          <p>Filter and inspect predictions from the final held-out test set.</p>
        </div>
        <span className="panel-tag">UP TO 500 RECORDS</span>
      </div>

      <Panel title="Search and filter" subtitle="Filtering is performed by the FastAPI transaction endpoint.">
        <form className="filter-form" onSubmit={onApply}>
          <label className="filter-field">
            <span>Simulation step</span>
            <input
              type="number"
              min="1"
              placeholder="Any step"
              value={filters.step}
              onChange={(event) => setFilters({ ...filters, step: event.target.value })}
            />
          </label>
          <label className="filter-field">
            <span>Minimum probability</span>
            <input
              type="number"
              min="0"
              max="1"
              step="0.01"
              placeholder="0.00"
              value={filters.min_probability}
              onChange={(event) => setFilters({ ...filters, min_probability: event.target.value })}
            />
          </label>
          <label className="filter-field">
            <span>Maximum probability</span>
            <input
              type="number"
              min="0"
              max="1"
              step="0.01"
              placeholder="1.00"
              value={filters.max_probability}
              onChange={(event) => setFilters({ ...filters, max_probability: event.target.value })}
            />
          </label>
          <label className="check-field">
            <input
              type="checkbox"
              checked={filters.flagged_only}
              onChange={(event) => setFilters({ ...filters, flagged_only: event.target.checked })}
            />
            Flagged only
          </label>
          <button className="button-primary" type="submit" disabled={loading}>
            <SlidersHorizontal size={15} /> Apply filters
          </button>
        </form>
      </Panel>

      <Panel
        title="Transaction records"
        subtitle="Select a row to inspect its prediction and known dataset label."
        action={<span className="panel-tag">{number(rows.length)} RESULTS</span>}
      >
        {loading ? (
          <div className="loading-line"><span className="spinner" /> Loading transaction records…</div>
        ) : rows.length === 0 ? (
          <EmptyState title="No matching records" detail="Try changing the filters and applying them again." />
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Test row ID</th>
                  <th>Step</th>
                  <th>Calibrated risk</th>
                  <th>Raw probability</th>
                  <th>Actual label</th>
                  <th>Model decision</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.test_row_index} onClick={() => onSelect(row)}>
                    <td className="mono">#{number(row.test_row_index)}</td>
                    <td>{number(row.step)}</td>
                    <td><span className={`risk-pill ${riskClass(row.calibrated_probability)}`}>{probability(row.calibrated_probability)}</span></td>
                    <td className="mono">{probability(row.raw_probability)}</td>
                    <td>
                      <span className={`label-pill ${row.actual_label === 1 ? "label-fraud" : "label-legit"}`}>
                        {row.actual_label === 1 ? "Fraud" : "Legitimate"}
                      </span>
                    </td>
                    <td>
                      <span className={`decision-pill ${row.flagged ? "decision-flagged" : "decision-clear"}`}>
                        {row.flagged ? "Flagged" : "Not flagged"}
                      </span>
                    </td>
                    <td><ChevronRight size={16} className="table-chevron" /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <div className="notice-bar notice-neutral">
        <AlertTriangle size={17} />
        <div>
          <strong>Ground-truth label visibility</strong>
          <span>
            Actual labels are available here because these are retrospective synthetic test records.
            A genuinely new transaction does not arrive with its fraud label.
          </span>
        </div>
      </div>
    </div>
  );
}

function TransactionModal({ transaction, onClose }) {
  if (!transaction) return null;

  return (
    <div className="modal-backdrop" onMouseDown={onClose}>
      <motion.div
        className="detail-modal"
        initial={{ opacity: 0, y: 14, scale: 0.98 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        onMouseDown={(event) => event.stopPropagation()}
      >
        <div className="modal-heading">
          <div>
            <span className="eyebrow">TEST RECORD DETAIL</span>
            <h3>Transaction #{number(transaction.test_row_index)}</h3>
          </div>
          <button className="icon-button" onClick={onClose} aria-label="Close detail"><X size={18} /></button>
        </div>
        <div className="modal-risk">
          <span>Calibrated fraud probability</span>
          <strong>{probability(transaction.calibrated_probability)}</strong>
          <span className={`risk-pill ${riskClass(transaction.calibrated_probability)}`}>
            {Number(transaction.calibrated_probability) >= 0.3937314151 ? "Above frozen threshold" : "Below frozen threshold"}
          </span>
        </div>
        <div className="modal-grid">
          <div><span>Simulation step</span><strong>{number(transaction.step)}</strong></div>
          <div><span>Raw probability</span><strong>{probability(transaction.raw_probability)}</strong></div>
          <div><span>Actual dataset label</span><strong>{transaction.actual_label === 1 ? "Fraud" : "Legitimate"}</strong></div>
          <div><span>Model decision</span><strong>{transaction.flagged ? "Flagged" : "Not flagged"}</strong></div>
        </div>
        <p className="modal-note">
          This record is from the held-out test evaluation. Its actual label is shown for analysis only.
        </p>
      </motion.div>
    </div>
  );
}

function ExplainabilityPage({ shap, localShap }) {
  const [selectedId, setSelectedId] = useState(null);
  const features = shap?.feature_importance || [];
  const examples = localShap?.examples || [];

  useEffect(() => {
    if (examples.length && selectedId === null) {
      setSelectedId(examples[0].edge_id);
    }
  }, [examples, selectedId]);

  const selected = examples.find((item) => item.edge_id === selectedId) || examples[0];

  const shapOption = useMemo(() => {
    const top = features.slice(0, 12).reverse();
    return {
      backgroundColor: "transparent",
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      grid: { left: 185, right: 30, top: 10, bottom: 22 },
      xAxis: {
        type: "value",
        axisLabel: { color: "#8493aa", fontSize: 10 },
        splitLine: { lineStyle: { color: "#1c2a3c", type: "dashed" } },
      },
      yAxis: {
        type: "category",
        data: top.map((item) => item.feature),
        axisLabel: { color: "#bcc8d9", fontSize: 10 },
        axisLine: { show: false },
        axisTick: { show: false },
      },
      series: [{
        name: "Mean absolute SHAP",
        type: "bar",
        barWidth: 12,
        data: top.map((item) => ({
          value: item.mean_absolute_shap,
          itemStyle: {
            color: item.mean_signed_shap < 0 ? "#2dbdd6" : "#9b82f6",
            borderRadius: [0, 5, 5, 0],
          },
        })),
      }],
    };
  }, [features]);

  return (
    <div className="page-content">
      <div className="page-intro">
        <div>
          <div className="eyebrow"><span className="eyebrow-dot" /> TREE SHAP EXPLAINABILITY</div>
          <h2>Understand model decisions</h2>
          <p>Native XGBoost TreeSHAP explanations computed on validation data.</p>
        </div>
        <span className="panel-tag">26 FEATURES · 943,289 ROWS</span>
      </div>

      <div className="metric-grid explain-metrics">
        <MetricCard icon={Brain} label="Features explained" value={number(shap?.feature_count)} detail="Global feature attribution" accent="violet" />
        <MetricCard icon={Database} label="Rows explained" value={number(shap?.rows_explained)} detail="Validation dataset" accent="cyan" />
        <MetricCard icon={Target} label="Local examples" value={number(examples.length)} detail="Highest-risk validation records" accent="amber" />
        <MetricCard icon={CheckCircle2} label="Prediction reproduction" value={Number(shap?.prediction_reproduction_max_difference ?? 0).toFixed(8)} detail="Maximum score difference" accent="green" />
      </div>

      <Panel title="Global feature importance" subtitle="Mean absolute SHAP contribution magnitude across the validation dataset.">
        {features.length ? (
          <ReactECharts option={shapOption} style={{ height: 390, width: "100%" }} notMerge />
        ) : (
          <EmptyState title="SHAP data unavailable" detail="The global explainability endpoint did not return feature data." />
        )}
        <div className="explain-note">
          <Brain size={16} />
          Mean absolute SHAP measures average impact magnitude. Mean signed SHAP describes average direction in raw model-margin space.
        </div>
      </Panel>

      <div className="content-grid content-grid-main local-grid">
        <Panel title="Local transaction explanations" subtitle="Select one of the twenty highest-risk validation examples.">
          <div className="local-example-list">
            {examples.map((item, index) => (
              <button
                key={item.edge_id}
                className={`local-example ${selected?.edge_id === item.edge_id ? "selected" : ""}`}
                onClick={() => setSelectedId(item.edge_id)}
              >
                <span className="local-rank">{String(index + 1).padStart(2, "0")}</span>
                <span className="local-id">
                  <strong>Edge #{number(item.edge_id)}</strong>
                  <small>Step {number(item.step)}</small>
                </span>
                <span className="local-prob">{probability(item.predicted_probability)}</span>
                <ChevronRight size={15} />
              </button>
            ))}
          </div>
        </Panel>

        <Panel
          title={selected ? `Edge #${number(selected.edge_id)}` : "Local explanation"}
          subtitle="Positive and negative contributions to the model's raw fraud score."
        >
          {selected ? (
            <>
              <div className="local-score">
                <span>Predicted probability</span>
                <strong>{probability(selected.predicted_probability)}</strong>
                <span className={`label-pill ${selected.true_label === 1 ? "label-fraud" : "label-legit"}`}>
                  Actual: {selected.true_label === 1 ? "Fraud" : "Legitimate"}
                </span>
              </div>
              <div className="contribution-section">
                <h4><ArrowUpRight size={15} /> Increased the raw score</h4>
                {selected.top_positive_contributions?.map((item) => (
                  <div className="contribution-row" key={item.feature}>
                    <span>{item.feature}</span>
                    <strong className="positive-value">+{Number(item.shap_value).toFixed(4)}</strong>
                  </div>
                ))}
              </div>
              <div className="contribution-section">
                <h4><ArrowDownRight size={15} /> Decreased the raw score</h4>
                {selected.top_negative_contributions?.map((item) => (
                  <div className="contribution-row" key={item.feature}>
                    <span>{item.feature}</span>
                    <strong className="negative-value">{Number(item.shap_value).toFixed(4)}</strong>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <EmptyState title="No local explanation" detail="Local examples are not available." />
          )}
        </Panel>
      </div>

      <div className="notice-bar notice-neutral">
        <AlertTriangle size={17} />
        <div>
          <strong>Interpretation boundary</strong>
          <span>SHAP explains the model's learned associations. It does not establish causality or prove that a feature caused a transaction to be fraudulent.</span>
        </div>
      </div>
    </div>
  );
}


function GraphPage() {
  const [draft, setDraft] = useState({
    model: "xgboost",
    limit: "300",
    min_score: "0",
    step_min: "",
    step_max: "",
    center_node: "",
  });

  const [applied, setApplied] = useState({
    model: "xgboost",
    limit: "300",
    min_score: "0",
    step_min: "",
    step_max: "",
    center_node: "",
  });

  const [network, setNetwork] = useState(null);
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [selected, setSelected] = useState(null);

  const containerRef = useRef(null);
  const cyRef = useRef(null);

  useEffect(() => {
    api.get("/api/v1/graph/summary")
      .then((response) => setSummary(response.data))
      .catch(() => setError("Unable to load graph summary."));
  }, []);

  const loadNetwork = useCallback(async (params) => {
    setLoading(true);
    setError("");
    setSelected(null);

    try {
      const query = {
        model: params.model,
        limit: Number(params.limit),
        min_score: Number(params.min_score || 0),
      };

      if (params.step_min !== "") {
        query.step_min = Number(params.step_min);
      }

      if (params.step_max !== "") {
        query.step_max = Number(params.step_max);
      }

      if (params.center_node !== "") {
        query.center_node = Number(params.center_node);
      }

      const response = await api.get("/api/v1/graph/network", {
        params: query,
      });

      setNetwork(response.data);
    } catch (err) {
      setNetwork(null);
      setError(
        err.response?.data?.detail ||
        "Unable to retrieve the transaction network. Check the backend."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadNetwork(applied);
  }, [applied, loadNetwork]);

  // Render the returned network using Cytoscape.js.
  useEffect(() => {
    if (!containerRef.current || !network) return;

    if (cyRef.current) {
      cyRef.current.destroy();
      cyRef.current = null;
    }

    const nodes = (network.nodes || []).map((node) => ({
      data: node.data,
      classes:
        Number(node.data.flagged_incident_edges) > 0
          ? "flagged-node"
          : "normal-node",
    }));

    const edges = (network.edges || []).map((edge) => ({
      data: edge.data,
      classes: edge.data.flagged ? "flagged-edge" : "normal-edge",
    }));

    const cy = cytoscape({
      container: containerRef.current,

      elements: [...nodes, ...edges],

      style: [
        {
          selector: "node",
          style: {
            "background-color": "#2387a5",
            "border-width": 1,
            "border-color": "#61cbe0",
            "width": "mapData(degree, 1, 12, 19, 43)",
            "height": "mapData(degree, 1, 12, 19, 43)",
            label: "data(label)",
            color: "#c9deeb",
            "font-size": 8,
            "font-weight": 600,
            "text-valign": "bottom",
            "text-halign": "center",
            "text-margin-y": 6,
            "text-outline-color": "#091522",
            "text-outline-width": 2,
            "min-zoomed-font-size": 7,
          },
        },
        {
          selector: "node.flagged-node",
          style: {
            "background-color": "#b94c6c",
            "border-color": "#ff8ca5",
            "border-width": 2,
          },
        },
        {
          selector: "node:selected",
          style: {
            "border-color": "#ffffff",
            "border-width": 4,
            "overlay-color": "#28c7e5",
            "overlay-opacity": 0.16,
            "overlay-padding": 7,
          },
        },
        {
          selector: "edge",
          style: {
            width: "mapData(selected_model_score, 0, 1, 1, 3.5)",
            "curve-style": "bezier",
            "line-color": "#347488",
            "target-arrow-color": "#347488",
            "target-arrow-shape": "triangle",
            "arrow-scale": 0.75,
            opacity: 0.64,
          },
        },
        {
          selector: "edge.flagged-edge",
          style: {
            "line-color": "#e96c88",
            "target-arrow-color": "#e96c88",
            width: 2.5,
            opacity: 0.9,
          },
        },
        {
          selector: "edge:selected",
          style: {
            "line-color": "#ffffff",
            "target-arrow-color": "#ffffff",
            width: 4,
            opacity: 1,
            "z-index": 999,
          },
        },
      ],

      layout: {
        name: "cose",
        animate: false,
        fit: true,
        padding: 38,
        nodeRepulsion: 6500,
        idealEdgeLength: 78,
        componentSpacing: 115,
        gravity: 0.25,
        numIter: 650,
        randomize: true,
      },

      minZoom: 0.1,
      maxZoom: 3,
      wheelSensitivity: 0.18,
      boxSelectionEnabled: true,
    });

    cy.on("tap", "node", (event) => {
      setSelected({
        kind: "node",
        data: { ...event.target.data() },
      });
    });

    cy.on("tap", "edge", (event) => {
      setSelected({
        kind: "edge",
        data: { ...event.target.data() },
      });
    });

    cy.on("tap", (event) => {
      if (event.target === cy) {
        setSelected(null);
      }
    });

    cyRef.current = cy;

    return () => {
      cy.destroy();
      if (cyRef.current === cy) cyRef.current = null;
    };
  }, [network]);

  const handleApply = (event) => {
    event.preventDefault();

    if (
      draft.step_min !== "" &&
      draft.step_max !== "" &&
      Number(draft.step_min) > Number(draft.step_max)
    ) {
      setError("Minimum simulation step cannot exceed maximum step.");
      return;
    }

    if (
      draft.center_node !== "" &&
      (!/^\d+$/.test(draft.center_node))
    ) {
      setError("Enter a valid non-negative internal node ID.");
      return;
    }

    setApplied({ ...draft });
  };

  const exploreSelectedNode = () => {
    if (selected?.kind !== "node") return;

    const next = {
      ...draft,
      center_node: selected.data.id,
    };

    setDraft(next);
    setApplied(next);
  };

  const clearCenterNode = () => {
    const next = { ...draft, center_node: "" };
    setDraft(next);
    setApplied(next);
  };

  const selectedModelInfo = summary?.models?.[applied.model];
  const count = network?.count || {};

  return (
    <div className="page-content">
      <div className="page-intro">
        <div>
          <div className="eyebrow">
            <span className="eyebrow-dot violet-dot" />
            TEMPORAL TRANSACTION NETWORK
          </div>
          <h2>Graph intelligence explorer</h2>
          <p>
            Explore actual validation transactions, account relationships
            and stored model-risk predictions.
          </p>
        </div>
        <span className="status-chip status-research">
          <Network size={13} /> VALIDATION GRAPH
        </span>
      </div>

      {error && (
        <div className="api-error">
          <AlertTriangle size={16} />
          <span>{error}</span>
          <button onClick={() => loadNetwork(applied)}>
            <RefreshCw size={14} /> Retry
          </button>
        </div>
      )}

      <div className="notice-bar notice-violet">
        <Network size={18} />
        <div>
          <strong>Research and retrospective network exploration</strong>
          <span>
            The graph uses stored validation predictions. Account IDs are
            internal identifiers. GraphSAGE scores are stored research
            predictions, not live inference.
          </span>
        </div>
      </div>

      <Panel
        title="Network configuration"
        subtitle="Configure the model, risk filter, simulation period and account neighborhood."
        action={<span className="panel-tag">EDGE ID ALIGNED</span>}
      >
        <form className="graph-filter-grid" onSubmit={handleApply}>
          <label className="filter-field">
            <span>Risk model</span>
            <select
              value={draft.model}
              onChange={(event) =>
                setDraft({ ...draft, model: event.target.value })
              }
            >
              <option value="xgboost">XGBoost · Primary</option>
              <option value="graphsage">GraphSAGE · Research</option>
            </select>
          </label>

          <label className="filter-field">
            <span>Maximum edges</span>
            <select
              value={draft.limit}
              onChange={(event) =>
                setDraft({ ...draft, limit: event.target.value })
              }
            >
              <option value="100">100 edges</option>
              <option value="200">200 edges</option>
              <option value="300">300 edges</option>
              <option value="500">500 edges</option>
              <option value="1000">1,000 edges</option>
            </select>
          </label>

          <label className="filter-field">
            <span>Minimum model score</span>
            <input
              type="number"
              min="0"
              max="1"
              step="0.01"
              value={draft.min_score}
              onChange={(event) =>
                setDraft({ ...draft, min_score: event.target.value })
              }
            />
          </label>

          <label className="filter-field">
            <span>Minimum simulation step</span>
            <input
              type="number"
              min="324"
              max="377"
              placeholder="324"
              value={draft.step_min}
              onChange={(event) =>
                setDraft({ ...draft, step_min: event.target.value })
              }
            />
          </label>

          <label className="filter-field">
            <span>Maximum simulation step</span>
            <input
              type="number"
              min="324"
              max="377"
              placeholder="377"
              value={draft.step_max}
              onChange={(event) =>
                setDraft({ ...draft, step_max: event.target.value })
              }
            />
          </label>

          <label className="filter-field">
            <span>Center account node ID</span>
            <input
              type="text"
              inputMode="numeric"
              placeholder="Optional node ID"
              value={draft.center_node}
              onChange={(event) =>
                setDraft({ ...draft, center_node: event.target.value })
              }
            />
          </label>

          <div className="graph-filter-actions">
            <button
              type="submit"
              className="button-primary"
              disabled={loading}
            >
              {loading ? (
                <span className="spinner" />
              ) : (
                <Network size={15} />
              )}
              {loading ? "Loading network" : "Build network"}
            </button>

            <button
              type="button"
              className="button-secondary"
              onClick={() => {
                const next = {
                  model: "xgboost",
                  limit: "300",
                  min_score: "0",
                  step_min: "",
                  step_max: "",
                  center_node: "",
                };
                setDraft(next);
                setApplied(next);
              }}
            >
              Reset
            </button>
          </div>
        </form>
      </Panel>

      <div className="graph-context-row">
        <div>
          <span className="context-label">SELECTED MODEL</span>
          <strong>
            {selectedModelInfo?.name || "XGBoost eta 0.05"}
          </strong>
        </div>
        <div>
          <span className="context-label">MODEL THRESHOLD</span>
          <strong>
            {Number(network?.selected_model_threshold || 0).toFixed(6)}
          </strong>
        </div>
        <div>
          <span className="context-label">SCORE DEFINITION</span>
          <strong>
            {selectedModelInfo?.score || "Calibrated probability"}
          </strong>
        </div>
        <div>
          <span className="context-label">GLOBAL ACCOUNT MAPPING</span>
          <strong>
            {number(summary?.global_account_nodes || 9073900)}
          </strong>
        </div>
      </div>

      <div className="metric-grid graph-metrics">
        <MetricCard
          icon={Network}
          label="Visible account nodes"
          value={number(count.nodes)}
          detail="Unique endpoints in this subgraph"
          accent="cyan"
        />
        <MetricCard
          icon={ArrowLeftRight}
          label="Visible transactions"
          value={number(count.edges)}
          detail="Returned validation edges"
          accent="violet"
        />
        <MetricCard
          icon={AlertTriangle}
          label="Model-flagged edges"
          value={number(count.flagged_edges)}
          detail="Above selected model threshold"
          accent="rose"
        />
        <MetricCard
          icon={Target}
          label="Known fraud labels"
          value={number(count.known_fraud_edges)}
          detail="Retrospective validation labels"
          accent="amber"
        />
      </div>

      <div className="graph-workspace">
        <Panel
          title="Transaction network"
          subtitle={
            network?.step_range?.minimum_returned != null
              ? `Returned simulation steps ${network.step_range.minimum_returned}–${network.step_range.maximum_returned}.`
              : "Waiting for transaction network data."
          }
          className="graph-visual-panel"
          action={
            <span className="panel-tag">
              {network?.selected_model?.toUpperCase() || "NETWORK"}
            </span>
          }
        >
          <div className="graph-legend">
            <span><i className="graph-legend-node" /> Account node</span>
            <span><i className="graph-legend-edge" /> Transaction</span>
            <span><i className="graph-legend-risk" /> Model flagged</span>
          </div>

          <div className="cytoscape-wrap">
            <div
              ref={containerRef}
              className="cytoscape-canvas"
              aria-label="Interactive transaction network"
            />

            {loading && (
              <div className="graph-overlay">
                <span className="spinner" />
                Constructing transaction network…
              </div>
            )}

            {!loading && network && network.edges?.length === 0 && (
              <div className="graph-overlay">
                <Database size={23} />
                No transactions match these filters.
              </div>
            )}
          </div>

          <div className="graph-footnote">
            Scroll to zoom · Drag to pan · Click a node or edge for details.
            Layout is limited to the returned subgraph.
          </div>
        </Panel>

        <Panel
          title="Selection intelligence"
          subtitle="Details for the selected graph element."
          className="graph-detail-panel"
        >
          {!selected && (
            <div className="graph-selection-empty">
              <div className="selection-icon"><Network size={23} /></div>
              <strong>No element selected</strong>
              <span>
                Select an account node or transaction edge in the graph to
                inspect its properties.
              </span>
            </div>
          )}

          {selected?.kind === "node" && (
            <div className="graph-selection-content">
              <span className="eyebrow">ACCOUNT NODE</span>
              <h3 className="selected-node-title">
                {selected.data.label}
              </h3>

              <div className="selection-stat-grid">
                <div>
                  <span>Internal node ID</span>
                  <strong className="mono">{selected.data.id}</strong>
                </div>
                <div>
                  <span>Visible degree</span>
                  <strong>{number(selected.data.degree)}</strong>
                </div>
                <div>
                  <span>Flagged incident edges</span>
                  <strong>{number(selected.data.flagged_incident_edges)}</strong>
                </div>
              </div>

              <p className="graph-detail-note">
                Degree and flagged-edge counts describe only the currently
                returned subgraph. They are not global account statistics.
              </p>

              <button
                className="button-primary graph-expand-button"
                onClick={exploreSelectedNode}
                disabled={loading}
              >
                <Search size={15} /> Explore this account
              </button>
            </div>
          )}

          {selected?.kind === "edge" && (
            <div className="graph-selection-content">
              <span className="eyebrow">TRANSACTION EDGE</span>
              <h3 className="selected-node-title">
                Transaction #{selected.data.id}
              </h3>

              <div className="edge-direction">
                <span>Node {selected.data.source}</span>
                <ArrowLeftRight size={16} />
                <span>Node {selected.data.target}</span>
              </div>

              <div className="selection-stat-grid">
                <div>
                  <span>Simulation step</span>
                  <strong>{number(selected.data.step)}</strong>
                </div>
                <div>
                  <span>Edge time</span>
                  <strong>{number(selected.data.edge_time)}</strong>
                </div>
                <div>
                  <span>Transaction type code</span>
                  <strong>{number(selected.data.type_code)}</strong>
                </div>
                <div>
                  <span>Log-transformed amount</span>
                  <strong>{Number(selected.data.amount_log1p).toFixed(4)}</strong>
                </div>
              </div>

              <div className="score-breakdown">
                <h4>Model prediction scores</h4>
                <div>
                  <span>Raw XGBoost</span>
                  <strong>{probability(selected.data.xgb_raw_probability)}</strong>
                </div>
                <div>
                  <span>Calibrated XGBoost</span>
                  <strong>{probability(selected.data.xgb_calibrated_probability)}</strong>
                </div>
                <div>
                  <span>GraphSAGE research score</span>
                  <strong>{probability(selected.data.graphsage_probability)}</strong>
                </div>
                <div>
                  <span>Selected model score</span>
                  <strong className="selected-score">
                    {probability(selected.data.selected_model_score)}
                  </strong>
                </div>
              </div>

              <div className="edge-label-row">
                <span>Actual validation label</span>
                <span className={`label-pill ${selected.data.actual_label === 1 ? "label-fraud" : "label-legit"}`}>
                  {selected.data.actual_label === 1 ? "Fraud" : "Legitimate"}
                </span>
              </div>

              <div className="edge-label-row">
                <span>Selected-model decision</span>
                <span className={`decision-pill ${selected.data.flagged ? "decision-flagged" : "decision-clear"}`}>
                  {selected.data.flagged ? "Flagged" : "Not flagged"}
                </span>
              </div>

              <p className="graph-detail-note">
                The actual fraud label is retrospective validation ground
                truth. It is not available for a new transaction.
              </p>
            </div>
          )}
        </Panel>
      </div>

      <div className="notice-bar notice-neutral">
        <AlertTriangle size={17} />
        <div>
          <strong>How to interpret the graph</strong>
          <span>
            The displayed network is score-ranked and bounded by your filters,
            rather than a random sample of the validation graph. The selected
            model's threshold is an operating policy, not proof of fraud.
            GraphSAGE probabilities are not separately calibrated.
          </span>
        </div>
      </div>
    </div>
  );
}

function ModelPage({ model, overview }) {
  const metrics = overview?.test_metrics || {};
  const operating = metrics.primary_frozen_operating_point || {};
  const policy = overview?.test_data_policy || {};
  const limitations = overview?.limitations || [];
  const parameters = model?.calibration_parameters || {};

  const policyRows = [
    ["Test used for model training", policy.test_used_for_training],
    ["Test used for calibration", policy.test_used_for_calibration],
    ["Test used for threshold selection", policy.test_used_for_threshold_selection],
    ["Test used for model selection", policy.test_used_for_model_selection],
    ["Threshold changed after test evaluation", policy.threshold_changed_after_test],
  ];

  return (
    <div className="page-content">
      <div className="page-intro">
        <div>
          <div className="eyebrow"><span className="eyebrow-dot" /> MODEL GOVERNANCE</div>
          <h2>Model & evaluation</h2>
          <p>Inspect the selected model, calibration parameters and test-data policy.</p>
        </div>
        <span className="status-chip status-frozen"><CheckCircle2 size={13} /> FINAL EVALUATION</span>
      </div>

      <div className="model-identity panel">
        <div className="model-symbol"><Cpu size={27} /></div>
        <div className="model-identity-copy">
          <span className="eyebrow">SELECTED FRAUD CLASSIFIER</span>
          <h3>{model?.selected_model || "XGBoost eta 0.05"}</h3>
          <p>{model?.model_checkpoint || "artifacts/checkpoints/xgboost_eta_005.json"}</p>
        </div>
        <div className="model-rounds">
          <strong>{number(model?.boosted_rounds || 175)}</strong>
          <span>Boosted rounds</span>
        </div>
      </div>

      <div className="content-grid content-grid-main">
        <Panel title="Calibration configuration" subtitle="Platt scaling fitted using validation data.">
          <div className="config-list">
            <div><span>Calibration method</span><strong>{parameters.method || "Platt scaling"}</strong></div>
            <div><span>Coefficient</span><strong className="mono">{Number(parameters.coefficient || 0).toFixed(8)}</strong></div>
            <div><span>Intercept</span><strong className="mono">{Number(parameters.intercept || 0).toFixed(8)}</strong></div>
            <div><span>Frozen threshold</span><strong className="mono">{Number(operating.threshold ?? model?.threshold_policy?.threshold ?? 0).toFixed(8)}</strong></div>
            <div><span>Threshold source</span><strong>{model?.threshold_policy?.source || "Validation steps 351–377"}</strong></div>
          </div>
        </Panel>

        <Panel title="Final test metrics" subtitle="Held-out evaluation; no test-based retuning.">
          <div className="config-list">
            <div><span>Test transactions</span><strong>{number(metrics.test_rows)}</strong></div>
            <div><span>Average precision / PR-AUC</span><strong>{Number(metrics.platt_calibrated?.average_precision_pr_auc || 0).toFixed(6)}</strong></div>
            <div><span>ROC-AUC</span><strong>{Number(metrics.platt_calibrated?.roc_auc || 0).toFixed(6)}</strong></div>
            <div><span>Precision</span><strong>{percent(operating.precision)}</strong></div>
            <div><span>Recall</span><strong>{percent(operating.recall)}</strong></div>
            <div><span>F1 score</span><strong>{Number(operating.f1 || 0).toFixed(6)}</strong></div>
          </div>
        </Panel>
      </div>

      <Panel title="Test-data integrity policy" subtitle="These checks protect the independence of the final held-out assessment.">
        <div className="policy-list">
          {policyRows.map(([label, value]) => (
            <div className="policy-row" key={label}>
              <span>{label}</span>
              <strong className={value === false ? "policy-pass" : "policy-fail"}>
                {value === false ? <><CheckCircle2 size={14} /> No</> : <><AlertTriangle size={14} /> Yes</>}
              </strong>
            </div>
          ))}
        </div>
      </Panel>

      <Panel title="Evaluation limitations" subtitle="Important interpretation notes from the final experiment report.">
        <div className="limitations-list">
          {limitations.map((item, index) => (
            <div key={index}><AlertTriangle size={15} /><span>{item}</span></div>
          ))}
        </div>
      </Panel>

      <Panel title="Feature contract" subtitle={`The scoring API expects ${model?.feature_count || 26} model features in the exact trained order.`}>
        <div className="feature-contract">
          {(model?.feature_names || []).map((feature, index) => (
            <span key={feature}><small>{String(index + 1).padStart(2, "0")}</small>{feature}</span>
          ))}
        </div>
      </Panel>
    </div>
  );
}

export default function App() {
  const [page, setPage] = useState("overview");
  const [health, setHealth] = useState(null);
  const [overview, setOverview] = useState(null);
  const [model, setModel] = useState(null);
  const [globalShap, setGlobalShap] = useState(null);
  const [localShap, setLocalShap] = useState(null);
  const [transactions, setTransactions] = useState([]);
  const [transactionLoading, setTransactionLoading] = useState(false);
  const [selectedTransaction, setSelectedTransaction] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const [apiError, setApiError] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [filters, setFilters] = useState({
    step: "",
    min_probability: "",
    max_probability: "",
    flagged_only: false,
  });

  const loadDashboard = useCallback(async () => {
    setRefreshing(true);
    setApiError("");

    const endpoints = [
      ["/api/health", setHealth],
      ["/api/v1/overview", setOverview],
      ["/api/v1/model", setModel],
      ["/api/v1/explainability/global", setGlobalShap],
      ["/api/v1/explainability/local?limit=20", setLocalShap],
    ];

    const results = await Promise.allSettled(
      endpoints.map(([url]) => api.get(url))
    );

    results.forEach((result, index) => {
      if (result.status === "fulfilled") {
        endpoints[index][1](result.value.data);
      } else {
        setApiError((current) => current || `Unable to load ${endpoints[index][0]}. Check that FastAPI is running.`);
      }
    });

    setRefreshing(false);
  }, []);

  const loadTransactions = useCallback(async () => {
    setTransactionLoading(true);
    try {
      const params = { limit: 100 };
      if (filters.step) params.step = Number(filters.step);
      if (filters.min_probability !== "") params.min_probability = Number(filters.min_probability);
      if (filters.max_probability !== "") params.max_probability = Number(filters.max_probability);
      if (filters.flagged_only) params.flagged_only = true;

      const response = await api.get("/api/v1/transactions", { params });
      setTransactions(response.data.records || []);
    } catch (error) {
      setApiError(error.response?.data?.detail || "Unable to load transaction records.");
      setTransactions([]);
    } finally {
      setTransactionLoading(false);
    }
  }, [filters]);

  useEffect(() => {
    loadDashboard();
  }, [loadDashboard]);

  useEffect(() => {
    if (page === "transactions") loadTransactions();
  }, [page]); // Filters are applied with the Apply filters button.

  const currentMeta = PAGE_META[page];
  const apiHealthy = health?.status === "healthy";

  return (
    <div className="app-shell">
      {sidebarOpen && <button className="mobile-backdrop" onClick={() => setSidebarOpen(false)} aria-label="Close menu" />}

      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><Shield size={22} /></div>
          <div className="brand-copy">
            <strong>FRAUD<span>SHIELD</span></strong>
            <small>AI INTELLIGENCE PLATFORM</small>
          </div>
          <button className="mobile-close icon-button" onClick={() => setSidebarOpen(false)}><X size={18} /></button>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <div className="workspace-selector">
          <div className="workspace-avatar">FS</div>
          <div><strong>Fraud Operations</strong><small>Research environment</small></div>
          <ChevronDown size={15} />
        </div>

        {["MONITOR", "INTELLIGENCE", "SYSTEM"].map((group) => (
          <div className="nav-group" key={group}>
            <div className="nav-group-title">{group}</div>
            {NAVIGATION.filter((item) => item.group === group).map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.id}
                  className={`nav-item ${page === item.id ? "active" : ""}`}
                  onClick={() => {
                    setPage(item.id);
                    setSidebarOpen(false);
                  }}
                >
                  <Icon size={17} />
                  <span>{item.label}</span>
                  {page === item.id && <i />}
                </button>
              );
            })}
          </div>
        ))}

        <div className="sidebar-spacer" />
        <div className="sidebar-status">
          <div className={`status-light ${apiHealthy ? "online" : "offline"}`} />
          <div><strong>{apiHealthy ? "API connected" : "API status"}</strong><small>{apiHealthy ? "All required artifacts available" : "Checking backend connection"}</small></div>
        </div>
        <div className="sidebar-bottom">
          <span>FRAUDSHIELD AI</span><span>v1.0.0</span>
        </div>
      </aside>

      <div className="main-shell">
        <header className="topbar">
          <div className="topbar-left">
            <button className="mobile-menu icon-button" onClick={() => setSidebarOpen(true)}><Menu size={20} /></button>
            <div className="breadcrumb">Workspace <ChevronRight size={13} /> <strong>{currentMeta.title}</strong></div>
          </div>
          <div className="topbar-right">
            <div className={`api-indicator ${apiHealthy ? "connected" : ""}`}>
              <span /> {apiHealthy ? "SYSTEM ONLINE" : "CONNECTING"}
            </div>
            <span className="topbar-divider" />
            <span className="topbar-date">{new Intl.DateTimeFormat("en-IN", { day: "2-digit", month: "short", year: "numeric" }).format(new Date())}</span>
            <button className="icon-button refresh-button" onClick={loadDashboard} disabled={refreshing} title="Refresh dashboard">
              <RefreshCw size={17} className={refreshing ? "spin" : ""} />
            </button>
            <div className="user-avatar">FS</div>
          </div>
        </header>

        <main className="main-content">
          <div className="page-heading">
            <div>
              <span className="heading-kicker">FINANCIAL CRIME INTELLIGENCE</span>
              <h1>{currentMeta.title}</h1>
              <p>{currentMeta.subtitle}</p>
            </div>
            <div className="heading-model">
              <span className="model-status-dot" />
              <div><strong>XGBoost eta 0.05</strong><small>Primary detection model</small></div>
            </div>
          </div>

          {apiError && (
            <div className="api-error">
              <AlertTriangle size={17} />
              <span>{apiError}</span>
              <button onClick={() => { setApiError(""); loadDashboard(); }}><RefreshCw size={14} /> Retry</button>
            </div>
          )}

          {page === "overview" && (
            <OverviewPage overview={overview} model={model} shap={globalShap} navigate={setPage} />
          )}
          {page === "transactions" && (
            <TransactionsPage
              rows={transactions}
              loading={transactionLoading}
              filters={filters}
              setFilters={setFilters}
              onApply={(event) => { event.preventDefault(); loadTransactions(); }}
              onSelect={setSelectedTransaction}
            />
          )}
          {page === "explainability" && (
            <ExplainabilityPage shap={globalShap} localShap={localShap} />
          )}
          {page === "graph" && <GraphPage />}
          {page === "model" && <ModelPage model={model} overview={overview} />}
        </main>

        <footer className="app-footer">
          <span><Shield size={13} /> FRAUDSHIELD AI</span>
          <span>Research & evaluation environment <i /> API-powered dashboard</span>
        </footer>
      </div>

      <TransactionModal
        transaction={selectedTransaction}
        onClose={() => setSelectedTransaction(null)}
      />
    </div>
  );
}
