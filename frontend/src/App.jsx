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
  BookOpen,
  CheckCircle2,
  CircleHelp,
  ChevronDown,
  ChevronRight,
  Clock3,
  Cpu,
  Database,
  Gauge,
  Globe,
  Info,
  MapPin,
  LayoutDashboard,
  LockKeyhole,
  Menu,
  Network,
  RefreshCw,
  Search,
  Server,
  Shield,
  ShieldCheck,
  ShieldAlert,
  SlidersHorizontal,
  Target,
  Wifi,
  X,
  Zap,
} from "lucide-react";
import "./App.css";
import "./design-system.css";
import "./premium-redesign.css";
import "./product-ui.css";
import "./soc-theme.css";
import "./soc-interactions.css";
import GlobalFraudIntelligencePage from "./GlobalFraudIntelligencePage.jsx";

const api = axios.create({ baseURL: "/" });

const NAVIGATION = [
  { id: "overview", label: "Overview", icon: LayoutDashboard, group: "MONITOR" },
  { id: "transactions", label: "Transaction explorer", icon: ArrowLeftRight, group: "MONITOR" },
  { id: "workbench", label: "Investigation studio", icon: ShieldAlert, group: "MONITOR" },
  { id: "explainability", label: "Explainable AI", icon: Brain, group: "INTELLIGENCE" },
  { id: "graph", label: "Network graph", icon: Network, group: "INTELLIGENCE" },
  { id: "global-intelligence", label: "Global fraud intelligence", icon: Globe, group: "INTELLIGENCE" },
  { id: "model", label: "Model governance", icon: Cpu, group: "SYSTEM" },
  { id: "infrastructure", label: "Global infrastructure", icon: Globe, group: "SYSTEM" },
];

const PAGE_META = {
  overview: {
    title: "Risk intelligence",
    subtitle: "Command center for fraud-risk monitoring and held-out evaluation.",
  },
  transactions: {
    title: "Transaction explorer",
    subtitle: "Search, segment and inspect risk-ranked transaction records.",
  },
  workbench: {
    title: "Investigation studio",
    subtitle: "Triage flagged events with prediction evidence and review context.",
  },
  explainability: {
    title: "Explainable AI",
    subtitle: "Understand the signals influencing model risk scores.",
  },
  graph: {
    title: "Network intelligence",
    subtitle: "Explore pseudonymized transaction relationships and risk signals.",
  },
  "global-intelligence": {
    title: "Global fraud intelligence",
    subtitle: "Explore country-level fraud statistics from official public sources.",
  },
  model: {
    title: "Model governance",
    subtitle: "Model configuration, calibration quality and evaluation policy.",
  },
  infrastructure: {
    title: "Global infrastructure",
    subtitle: "Actual hosting region, API availability and browser-measured response time.",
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
function identifier(value) {
  if (value === null || value === undefined || value === "") return "—";
  return String(value);
}


function scoreWidth(value) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return "0%";
  return `${Math.min(100, Math.max(0, parsed * 100))}%`;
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

function OverviewPage({ overview, model, shap, health, graphPreview, topTransactions, navigate, onOpenInsight, onSelectTransaction }) {
  const metrics = overview?.test_metrics || {};
  const operating = metrics.primary_frozen_operating_point || {};
  const calibrated = metrics.platt_calibrated || {};
  const prevalence = metrics.fraud_prevalence;
  const assets = Object.entries(health?.assets || {});
  const readyAssets = assets.filter(([, ready]) => Boolean(ready)).length;
  const assetPercent = assets.length ? (readyAssets / assets.length) * 100 : 0;
  const featureImportance = [...(shap?.feature_importance || [])]
    .sort((a, b) => Number(b.mean_absolute_shap || 0) - Number(a.mean_absolute_shap || 0))
    .slice(0, 6);
  const maxFeatureImpact = Math.max(
    1e-12,
    ...featureImportance.map((item) => Number(item.mean_absolute_shap || 0))
  );
  const graphNodes = graphPreview?.nodes || [];
  const graphEdges = graphPreview?.edges || [];
  const flaggedPredictions = Number(operating.true_positives || 0) + Number(operating.false_positives || 0);
  const threshold = operating.threshold ?? model?.threshold_policy?.threshold;
  const thresholdLabel = Number.isFinite(Number(threshold))
    ? Number(threshold).toFixed(6)
    : "Not available";

  const readinessOption = useMemo(() => ({
    backgroundColor: "transparent",
    series: [{
      type: "gauge",
      startAngle: 210,
      endAngle: -30,
      min: 0,
      max: 100,
      radius: "94%",
      center: ["50%", "61%"],
      pointer: { show: true, length: "60%", width: 4, itemStyle: { color: "#79baff" } },
      progress: {
        show: true,
        width: 9,
        roundCap: true,
        itemStyle: { color: "#4f9dff", shadowBlur: 10, shadowColor: "rgba(37,201,170,.3)" },
      },
      axisLine: { lineStyle: { width: 9, color: [[1, "#263a40"]] } },
      axisTick: { show: false },
      splitLine: { show: false },
      axisLabel: { show: false },
      anchor: { show: true, size: 8, itemStyle: { color: "#d6fff4", borderColor: "#4f9dff", borderWidth: 2 } },
      title: { show: true, offsetCenter: [0, "47%"], color: "#91aeb0", fontSize: 10 },
      detail: {
        valueAnimation: true,
        offsetCenter: [0, "9%"],
        color: "#f0faf8",
        fontSize: 27,
        fontWeight: 750,
        formatter: "{value}%",
      },
      data: [{ value: assetPercent, name: assets.length ? "ASSET READINESS" : "AWAITING HEALTH CHECK" }],
    }],
  }), [assetPercent, assets.length]);

  const networkOption = useMemo(() => {
    const nodes = graphNodes.map((entry) => {
      const node = entry.data || entry;
      const flagged = Number(node.flagged_incident_edges || 0) > 0;
      return {
        id: String(node.id),
        name: String(node.label || node.id),
        value: Number(node.degree || 1),
        symbolSize: Math.max(9, Math.min(22, 7 + Math.sqrt(Number(node.degree || 1)) * 3)),
        itemStyle: {
          color: flagged ? "#ef6578" : "#579fff",
          borderColor: flagged ? "#ff9ca9" : "#c2d8ff",
          borderWidth: 1.3,
          shadowBlur: flagged ? 9 : 7,
          shadowColor: flagged ? "rgba(239,101,120,.45)" : "rgba(38,203,176,.38)",
        },
        label: { show: false },
      };
    });
    const links = graphEdges.map((entry) => {
      const edge = entry.data || entry;
      const flagged = Boolean(edge.flagged);
      return {
        source: String(edge.source),
        target: String(edge.target),
        value: Number(edge.selected_model_score || 0),
        lineStyle: {
          color: flagged ? "rgba(239,101,120,.72)" : "rgba(65,190,174,.55)",
          width: flagged ? 1.8 : 1,
          curveness: 0.12,
          opacity: .88,
        },
      };
    });
    return {
      backgroundColor: "transparent",
      animationDuration: 900,
      tooltip: {
        trigger: "item",
        backgroundColor: "#101c22",
        borderColor: "#31515a",
        textStyle: { color: "#e8f7f3", fontSize: 10 },
        formatter: (params) => {
          if (params.dataType === "edge") {
            return "Transaction connection<br/>Selected model score: " +
              (Number(params.data.value) * 100).toFixed(3) + "%";
          }
          return "Pseudonymized account<br/>Observed links: " + Number(params.data.value || 0);
        },
      },
      series: [{
        type: "graph",
        layout: "force",
        data: nodes,
        links,
        roam: true,
        draggable: true,
        focusNodeAdjacency: true,
        symbol: "circle",
        edgeSymbol: ["none", "none"],
        label: { show: false },
        force: {
          repulsion: 150,
          gravity: .12,
          edgeLength: [38, 94],
          friction: .72,
          layoutAnimation: true,
        },
        lineStyle: { opacity: .68, width: 1, curveness: .1 },
        emphasis: {
          focus: "adjacency",
          label: { show: true, color: "#eafff8", fontSize: 9, position: "right" },
          lineStyle: { width: 2 },
        },
        blur: { itemStyle: { opacity: .16 }, lineStyle: { opacity: .08 } },
      }],
    };
  }, [graphNodes, graphEdges]);

  const compositionOption = useMemo(() => ({
    backgroundColor: "transparent",
    tooltip: { trigger: "item", formatter: "{b}: {c} ({d}%)" },
    series: [{
      type: "pie",
      radius: ["66%", "84%"],
      center: ["50%", "48%"],
      avoidLabelOverlap: true,
      label: { show: false },
      itemStyle: { borderColor: "#101b20", borderWidth: 3 },
      data: [
        { value: metrics.fraud_cases || 0, name: "Fraud cases", itemStyle: { color: "#ef6578" } },
        { value: metrics.legitimate_cases || 0, name: "Legitimate", itemStyle: { color: "#579fff" } },
      ],
    }],
  }), [metrics.fraud_cases, metrics.legitimate_cases]);

  return (
    <div className="page-content soc-dashboard">
      <div className="soc-page-title">
        <div>
          <div className="soc-kicker"><span /> FINANCIAL CRIME INTELLIGENCE <i /> PAYSIM RESEARCH ENVIRONMENT</div>
          <h2>Fraud operations center</h2>
          <p>Monitor held-out transaction risk, explore account relationships and inspect model evidence.</p>
        </div>
        <div className="soc-title-actions">
          <span className="soc-env-chip"><i /> RETROSPECTIVE DATA</span>
          <button className="soc-ghost-button" onClick={() => navigate("model")}>
            Model governance <ChevronRight size={14} />
          </button>
        </div>
      </div>

      <div className="soc-ops-grid">
        <aside className="soc-left-column">
          <section className="soc-panel soc-health-panel">
            <div className="soc-panel-heading">
              <div><span className="soc-overline">SYSTEM STATUS</span><h3>Model asset health</h3></div>
              <span className="soc-live-mark"><i /> {health?.status === "healthy" ? "HEALTHY" : "CHECK"}</span>
            </div>
            <ReactECharts option={readinessOption} style={{ height: 178, width: "100%" }} notMerge />
            <div className="soc-health-count">
              <strong>{readyAssets}/{assets.length || 7}</strong>
              <span>required assets available</span>
            </div>
            <div className="soc-asset-list">
              {assets.map(([name, ready]) => (
                <div key={name}>
                  <span className={ready ? "asset-dot ready" : "asset-dot missing"} />
                  <span>{name.replaceAll("_", " ")}</span>
                  <strong>{ready ? "READY" : "MISSING"}</strong>
                </div>
              ))}
            </div>
          </section>

          <section className="soc-panel soc-signals-panel">
            <div className="soc-panel-heading">
              <div><span className="soc-overline">TREE SHAP</span><h3>Leading model signals</h3></div>
              <button className="soc-text-button" onClick={() => navigate("explainability")}>DETAILS <ArrowUpRight size={12} /></button>
            </div>
            <p className="soc-panel-caption">Global mean absolute feature contribution.</p>
            {featureImportance.length ? featureImportance.map((item, index) => (
              <div className="soc-signal-row" key={item.feature}>
                <div className="soc-signal-top">
                  <span>{String(index + 1).padStart(2, "0")} <b>{item.feature}</b></span>
                  <strong>{Number(item.mean_absolute_shap || 0).toFixed(4)}</strong>
                </div>
                <div className="soc-signal-track"><i style={{ width: (Number(item.mean_absolute_shap || 0) / maxFeatureImpact * 100) + "%" }} /></div>
              </div>
            )) : <EmptyState title="SHAP data unavailable" detail="Global feature importance has not loaded." />}
            <div className="soc-panel-footnote">SHAP describes model behaviour; it does not establish causality.</div>
          </section>
        </aside>

        <main className="soc-center-column">
          <section className="soc-panel soc-network-panel">
            <div className="soc-panel-heading soc-network-heading">
              <div>
                <span className="soc-overline">TEMPORAL ACCOUNT GRAPH</span>
                <h3>Transaction network topology</h3>
                <p>Risk-ranked validation connections · pseudonymized account identifiers</p>
              </div>
              <div className="soc-graph-legend">
                <span><i className="legend-risk" /> Model-flagged edge</span>
                <span><i className="legend-normal" /> Other edge</span>
              </div>
            </div>
            {graphNodes.length ? (
              <ReactECharts
                option={networkOption}
                style={{ height: 336, width: "100%" }}
                notMerge
                lazyUpdate
                onEvents={{
                  click: (params) => {
                    if (params.dataType === "node") {
                      onOpenInsight({
                        title: "Pseudonymized account node",
                        value: String(params.data?.name || "Account node"),
                        summary: "This is an anonymized endpoint in the returned validation subgraph.",
                        interpretation: "Select Network graph for the full Cytoscape workspace. Degree and flagged-edge counts are calculated only within the bounded graph returned by the current query.",
                        scope: "Returned synthetic PaySim validation subgraph.",
                        caution: "This identifier is not a bank account number or real customer's identity."
                      });
                    } else if (params.dataType === "edge") {
                      onOpenInsight({
                        title: "Validation transaction connection",
                        value: probability(params.data?.value),
                        summary: "This is the selected model score attached to a synthetic validation graph edge.",
                        interpretation: "A score at or above the model-specific threshold is marked for review in the research graph. It does not establish a confirmed fraud event.",
                        scope: "Precomputed XGBoost or GraphSAGE validation graph prediction.",
                        caution: "GraphSAGE scores are not separately calibrated and should not be compared as calibrated probabilities."
                      });
                    }
                  }
                }}
              />
            ) : (
              <div className="soc-network-empty">
                <Network size={27} />
                <strong>Network preview unavailable</strong>
                <span>The graph API has not returned a validation subgraph.</span>
              </div>
            )}
            <div className="soc-network-footer">
              <span><i className="legend-risk" /> Flagged connections: {number(graphPreview?.count?.flagged_edges ?? 0)}</span>
              <span><i className="legend-normal" /> Accounts: {number(graphPreview?.count?.nodes ?? 0)}</span>
              <span>Transactions: {number(graphPreview?.count?.edges ?? 0)}</span>
              <button className="soc-text-button" onClick={() => navigate("graph")}>OPEN GRAPH <ArrowUpRight size={12} /></button>
            </div>
          </section>

          <section className="soc-kpi-strip" aria-label="Interactive evaluation insights">
            <button type="button" onClick={() => onOpenInsight({title:"Test transactions",value:number(metrics.test_rows),summary:"This is the number of rows in the final chronological held-out PaySim test split.",interpretation:"The test set is used to report the selected model's final evaluation. It is not a live transaction stream and does not represent visitors' personal accounts.",scope:"Final held-out synthetic PaySim test set.",caution:"Do not interpret this count as transactions processed by a real bank or by visitors of this website."})}>
              <span className="kpi-mark teal"><Activity size={15} /></span><small>TEST TRANSACTIONS</small><strong>{number(metrics.test_rows)}</strong><em>Held-out records</em><i>VIEW INSIGHT</i>
            </button>
            <button type="button" onClick={() => onOpenInsight({title:"Model-flagged predictions",value:number(flaggedPredictions),summary:"The aggregate number of true-positive plus false-positive predictions at the frozen operating threshold.",interpretation:"A flagged result means the model score met or exceeded the chosen threshold. It does not prove that a transaction is fraudulent. Individual test labels remain withheld in the public interface.",scope:"Aggregate XGBoost held-out evaluation report.",caution:"A production investigator would need independent evidence and a governed review process before taking action."})}>
              <span className="kpi-mark rose"><ShieldAlert size={15} /></span><small>MODEL-FLAGGED</small><strong>{number(flaggedPredictions)}</strong><em>At frozen threshold</em><i>VIEW INSIGHT</i>
            </button>
            <button type="button" onClick={() => onOpenInsight({title:"Precision",value:percent(operating.precision),summary:"Of the model's flagged predictions in the held-out evaluation, the proportion that corresponded to positive labels in the research test report.",interpretation:"Precision is a retrospective evaluation metric. It estimates how often alerts were correct in this labelled test experiment; it is not a guarantee for future or real-world transactions.",scope:"Final held-out PaySim test set at the frozen threshold.",caution:"Precision may change when fraud prevalence, customer behaviour or data quality changes."})}>
              <span className="kpi-mark violet"><Target size={15} /></span><small>PRECISION</small><strong>{percent(operating.precision)}</strong><em>Held-out evaluation</em><i>VIEW INSIGHT</i>
            </button>
            <button type="button" onClick={() => onOpenInsight({title:"Recall",value:percent(operating.recall),summary:"The proportion of labelled fraud cases in the held-out research test set that the model flagged at the frozen threshold.",interpretation:"Recall measures coverage of positive cases in the retrospective test. A lower recall means some positive cases were missed at this operating point.",scope:"Final held-out PaySim test set at the frozen threshold.",caution:"Recall alone does not describe false-alarm burden, cost, fairness or real-world effectiveness."})}>
              <span className="kpi-mark amber"><Gauge size={15} /></span><small>RECALL</small><strong>{percent(operating.recall)}</strong><em>Held-out evaluation</em><i>VIEW INSIGHT</i>
            </button>
          </section>

          <section className="soc-panel soc-records-panel">
            <div className="soc-panel-heading">
              <div><span className="soc-overline">MODEL OUTPUT</span><h3>Highest-risk test records</h3></div>
              <button className="soc-text-button" onClick={() => navigate("transactions")}>VIEW EXPLORER <ArrowUpRight size={12} /></button>
            </div>
            <div className="soc-table-wrap">
              <table className="soc-table">
                <thead><tr><th>TEST RECORD</th><th>STEP</th><th>CALIBRATED RISK</th><th>MODEL DECISION</th></tr></thead>
                <tbody>
                  {topTransactions.map((row) => (
                    <tr key={row.test_row_index} onClick={() => onSelectTransaction(row)} role="button" tabIndex={0} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") onSelectTransaction(row); }}>
                      <td><span className="soc-record-id">#{number(row.test_row_index)}</span></td>
                      <td>{number(row.step)}</td>
                      <td><span className={"soc-risk-value " + (row.flagged ? "high" : "normal")}>{probability(row.calibrated_probability)}</span></td>
                      <td><span className={"soc-decision " + (row.flagged ? "flagged" : "clear")}>{row.flagged ? "FLAGGED" : "NOT FLAGGED"}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {!topTransactions.length && <div className="soc-table-empty">Awaiting ranked transaction records…</div>}
            </div>
            <div className="soc-table-disclaimer">Synthetic PaySim test predictions · individual outcome labels are withheld.</div>
          </section>
        </main>

        <aside className="soc-right-column">
          <section className="soc-panel soc-composition-panel">
            <div className="soc-panel-heading">
              <div><span className="soc-overline">HELD-OUT DATASET</span><h3>Class distribution</h3></div>
              <span className="soc-mini-tag">TEST SPLIT</span>
            </div>
            <div className="soc-composition-chart">
              {metrics.test_rows ? (
                <>
                  <ReactECharts option={compositionOption} style={{ height: 176, width: "100%" }} notMerge />
                  <div className="soc-composition-center"><strong>{percent(prevalence, 3)}</strong><span>FRAUD PREVALENCE</span></div>
                </>
              ) : <EmptyState title="No evaluation data" detail="Waiting for test metrics." />}
            </div>
            <div className="soc-composition-legend">
              <div><span><i className="legend-risk" /> Fraud cases</span><strong>{number(metrics.fraud_cases)}</strong></div>
              <div><span><i className="legend-normal" /> Legitimate</span><strong>{number(metrics.legitimate_cases)}</strong></div>
            </div>
          </section>

          <section className="soc-panel soc-quality-panel">
            <div className="soc-panel-heading">
              <div><span className="soc-overline">MODEL EVALUATION</span><h3>Detection quality</h3></div>
              <span className="soc-mini-tag">XGBOOST</span>
            </div>
            {[
              ["PR-AUC", calibrated.average_precision_pr_auc, 5],
              ["ROC-AUC", calibrated.roc_auc, 5],
              ["Brier score", calibrated.brier_score, 6],
              ["F1 score", operating.f1, 4],
            ].map(([label, value, digits]) => (
              <div className="soc-quality-row" key={label}>
                <span>{label}</span><strong>{Number(value || 0).toFixed(digits)}</strong>
              </div>
            ))}
            <div className="soc-quality-foot">
              <span>FROZEN THRESHOLD</span><strong>{thresholdLabel}</strong>
              <small>Validation steps 351–377 · Platt calibrated</small>
            </div>
            <button className="soc-full-button" onClick={() => navigate("model")}>OPEN MODEL GOVERNANCE <ChevronRight size={13} /></button>
          </section>

          <section className="soc-research-note">
            <AlertTriangle size={16} />
            <div><strong>Research environment</strong><p>Synthetic PaySim data and retrospective validation/test predictions. Not a live bank or payment-network feed.</p></div>
          </section>
        </aside>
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
        subtitle="Select a record to inspect its model score and decision. Individual ground-truth labels are withheld from this public explorer."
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
                  <th>Ground truth</th>
                  <th>Model decision</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.test_row_index} onClick={() => onSelect(row)} role="button" tabIndex={0} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") onSelect(row); }}>
                    <td className="mono">#{number(row.test_row_index)}</td>
                    <td>{number(row.step)}</td>
                    <td><span className={`risk-pill ${riskClass(row.calibrated_probability)}`}>{probability(row.calibrated_probability)}</span></td>
                    <td className="mono">{probability(row.raw_probability)}</td>
                    <td>
                      <span className="label-pill label-withheld">Withheld</span>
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
          <strong>Ground-truth labels are withheld</strong>
          <span>
            This public workspace shows model predictions only. Individual outcome labels are not exposed;
            aggregate evaluation metrics remain available in Model governance.
          </span>
        </div>
      </div>
    </div>
  );
}

function ClickableMetricCard({ icon: Icon, label, value, detail, accent = "cyan", onClick }) {
  return (
    <button type="button" className={`metric-card interactive-metric-card accent-${accent}`} onClick={onClick}>
      <span className="metric-top">
        <span className="metric-label">{label}</span>
        <span className="metric-icon"><Icon size={18} /></span>
      </span>
      <strong className="metric-value">{value}</strong>
      <span className="metric-detail">{detail}</span>
      <span className="interactive-card-hint">OPEN INSIGHT <ChevronRight size={11} /></span>
    </button>
  );
}

function InsightDialog({ insight, onClose }) {
  if (!insight) return null;
  return (
    <div className="soc-dialog-backdrop" onMouseDown={onClose}>
      <motion.section
        className="soc-insight-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="soc-insight-title"
        initial={{ opacity: 0, y: 18, scale: .98 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        onMouseDown={(event) => event.stopPropagation()}
      >
        <div className="soc-dialog-header">
          <div><span className="soc-overline">METRIC INSIGHT</span><h2 id="soc-insight-title">{insight.title}</h2></div>
          <button className="icon-button" onClick={onClose} aria-label="Close insight"><X size={17} /></button>
        </div>
        <div className="soc-dialog-value">{insight.value}</div>
        <p className="soc-dialog-summary">{insight.summary}</p>
        <div className="soc-dialog-block"><strong>How to interpret it</strong><p>{insight.interpretation}</p></div>
        <div className="soc-dialog-block"><strong>Data scope</strong><p>{insight.scope}</p></div>
        <div className="soc-dialog-caution"><AlertTriangle size={15} /><span>{insight.caution}</span></div>
        <button className="soc-dialog-close" onClick={onClose}>Close insight</button>
      </motion.section>
    </div>
  );
}

function ProductGuideDialog({ onClose }) {
  return (
    <div className="soc-dialog-backdrop soc-guide-backdrop" onMouseDown={onClose}>
      <motion.section
        className="soc-guide-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="soc-guide-title"
        initial={{ opacity: 0, x: 24 }}
        animate={{ opacity: 1, x: 0 }}
        onMouseDown={(event) => event.stopPropagation()}
      >
        <div className="soc-dialog-header">
          <div><span className="soc-overline">PUBLIC DEMO · QUICK START</span><h2 id="soc-guide-title">How to use FraudShield AI</h2></div>
          <button className="icon-button" onClick={onClose} aria-label="Close guide"><X size={17} /></button>
        </div>
        <div className="soc-guide-intro">
          FraudShield AI is a research workspace for learning how transaction-risk models, explainability and network analysis fit together.
        </div>
        <div className="soc-guide-step">
          <b>01</b><div><strong>Start at Risk intelligence</strong><p>Check the model asset status, dataset coverage, held-out performance and frozen decision threshold. This is the evaluation summary, not a live bank account status.</p></div>
        </div>
        <div className="soc-guide-step">
          <b>02</b><div><strong>Explore a test prediction</strong><p>Open Transaction explorer, filter by simulation step or risk probability, then select a row. Review its raw score, calibrated score and threshold decision. Individual ground-truth labels are withheld.</p></div>
        </div>
        <div className="soc-guide-step">
          <b>03</b><div><strong>Investigate a synthetic network</strong><p>Open Network graph, choose XGBoost or GraphSAGE, adjust the score and step filters, then hover or select an account or transaction connection for details.</p></div>
        </div>
        <div className="soc-guide-step">
          <b>04</b><div><strong>Understand the model</strong><p>Explainable AI shows global feature influence and local SHAP examples. Model governance explains calibration, test policy and known limitations.</p></div>
        </div>
        <div className="soc-guide-section">
          <span className="soc-overline">ILLUSTRATIVE RISK PATTERNS TO LEARN ABOUT</span>
          <p>Research teams may examine unusual outgoing-transfer frequency or value, abrupt changes from an account's historical activity, and network structures where many senders connect to a small set of recipients. These are investigation signals that need context—not proof of fraud, and not claims that these incidents occurred in this synthetic demo.</p>
        </div>
        <div className="soc-guide-section">
          <span className="soc-overline">WHO IS THIS FOR?</span>
          <p>Students, researchers, data-science learners and practitioners exploring a reproducible fraud-detection experiment.</p>
        </div>
        <div className="soc-guide-section soc-guide-limits">
          <span className="soc-overline">WHAT THIS PUBLIC DEMO DOES NOT DO</span>
          <ul>
            <li>It does not connect to a visitor's bank, UPI, card or payment account.</li>
            <li>It cannot show personal balances, real-time transfers or confirmed live fraud alerts.</li>
            <li>It has no user authentication or persistent case-management account.</li>
            <li>Its PaySim data is synthetic; model flags are predictions, not confirmed fraud findings.</li>
          </ul>
        </div>
        <div className="soc-guide-footer">
          <strong>Illustrative workflow</strong>
          <span>Synthetic transaction data → engineered model features → XGBoost score → Platt calibration → frozen threshold → review prediction.</span>
        </div>
        <div className="soc-guide-section soc-realworld-help">
          <span className="soc-overline">SUSPECT A REAL FINANCIAL CYBER FRAUD IN INDIA?</span>
          <p>This website cannot detect or report your personal bank transactions. Contact your bank using its official channel and report suspected cyber-financial fraud through the Government of India's 1930 helpline or National Cyber Crime Reporting Portal.</p>
          <div className="soc-realworld-actions">
            <a href="tel:1930">Call 1930</a>
            <a href="https://cybercrime.gov.in/" target="_blank" rel="noreferrer">Open cybercrime.gov.in <ArrowUpRight size={12}/></a>
          </div>
        </div>
        <button className="soc-dialog-close" onClick={onClose}>Got it</button>
      </motion.section>
    </div>
  );
}

function DemoProfilePopover({ onClose, onOpenGuide }) {
  return (
    <div className="soc-profile-popover">
      <div className="soc-profile-head"><span className="soc-profile-avatar">GD</span><div><strong>Guest demo</strong><small>Public research workspace</small></div></div>
      <div className="soc-profile-status"><i /> No bank account connected</div>
      <p>This site does not collect or display your personal financial account information.</p>
      <button onClick={onOpenGuide}><BookOpen size={14} /> How to use this demo</button>
      <button onClick={onClose}>Close</button>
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
        <div className="soc-transaction-score-bars">
          <div><span>Raw XGBoost score</span><strong>{probability(transaction.raw_probability)}</strong><i><b style={{width:scoreWidth(transaction.raw_probability)}} /></i></div>
          <div><span>Platt-calibrated score</span><strong>{probability(transaction.calibrated_probability)}</strong><i><b style={{width:scoreWidth(transaction.calibrated_probability)}} /></i></div>
          <div><span>Frozen decision threshold</span><strong>39.3731%</strong><i><b className="threshold-line" style={{width:"39.3731%"}} /></i></div>
        </div>
        <div className="modal-grid">
          <div><span>Test record ID</span><strong>#{number(transaction.test_row_index)}</strong></div>
          <div><span>Simulation step</span><strong>{number(transaction.step)}</strong></div>
          <div><span>Ground-truth label</span><strong>Withheld</strong></div>
          <div><span>Model decision</span><strong>{transaction.flagged ? "Flagged for review" : "Below threshold"}</strong></div>
        </div>
        <div className="soc-transaction-interpretation">
          <span className="soc-overline">WHAT THIS RESULT MEANS</span>
          <strong>{transaction.flagged ? "The model score crossed its frozen review threshold." : "The model score stayed below its frozen review threshold."}</strong>
          <p>{transaction.flagged
            ? "This is a model-generated review signal from the synthetic test set. It is not a confirmed fraud case."
            : "This record was not flagged at the selected operating point. A low score does not prove that an event is legitimate."}</p>
        </div>
        <div className="soc-transaction-meta">
          <span>Dataset <b>PaySim synthetic · final held-out test</b></span>
          <span>Model <b>XGBoost eta 0.05 + Platt scaling</b></span>
          <span>Record detail availability <b>Prediction fields only</b></span>
        </div>
        <p className="modal-note">
          The public test prediction artifact contains the record index, simulation step and model probabilities.
          It does not expose customer identities, raw account details, transaction amount or individual outcome labels.
        </p>
      </motion.div>
    </div>
  );
}

function ExplainabilityPage({ shap, localShap }) {
  const [activeTab, setActiveTab] = useState("global");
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
      <div className="soc-explain-tabs" role="tablist" aria-label="Explainability views">
        <button role="tab" aria-selected={activeTab === "global"} className={activeTab === "global" ? "active" : ""} onClick={() => setActiveTab("global")}>Global drivers</button>
        <button role="tab" aria-selected={activeTab === "local"} className={activeTab === "local" ? "active" : ""} onClick={() => setActiveTab("local")}>Local case study</button>
        <button role="tab" aria-selected={activeTab === "guide"} className={activeTab === "guide" ? "active" : ""} onClick={() => setActiveTab("guide")}>How to read SHAP</button>
      </div>


      {activeTab === "global" && (
        <div className="soc-explain-view">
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
        </div>
      )}
      {activeTab === "local" && (
        <div className="soc-explain-view">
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
                <span className="label-pill label-withheld">
                  Outcome label withheld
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
        </div>
      )}
      {activeTab === "guide" && (
        <div className="soc-shap-guide">
          <article><strong>Global importance</strong><p>Mean absolute SHAP ranks which features have the largest average influence on the model output across the validation explanation set.</p></article>
          <article><strong>Positive contribution</strong><p>A positive SHAP contribution pushes the model's raw score upward for the selected example; it is not proof that the feature caused fraud.</p></article>
          <article><strong>Negative contribution</strong><p>A negative SHAP contribution pushes the model's raw score downward for that example. It does not certify the transaction as legitimate.</p></article>
          <article><strong>Local explanation</strong><p>Choose one of the supplied validation examples to see its prediction and strongest positive and negative feature contributions.</p></article>
          <article><strong>Raw margin space</strong><p>Signed SHAP values are contributions in the model's raw output space. They should not be read as direct percentage-point changes in calibrated probability.</p></article>
          <article><strong>Interpretation limit</strong><p>SHAP explains how the model used its inputs. It does not establish causality, reveal a person's intent or independently confirm a financial crime.</p></article>
        </div>
      )}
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



function buildComponentGridPositions(nodes, edges, width, height) {
  const adjacency = new Map();
  const directedEdgeByPair = new Map();

  for (const node of nodes) {
    adjacency.set(String(node.data.id), []);
  }

  for (const edge of edges) {
    const source = String(edge.data.source);
    const target = String(edge.data.target);

    if (adjacency.has(source) && adjacency.has(target)) {
      adjacency.get(source).push(target);
      adjacency.get(target).push(source);

      const pairKey = [source, target].sort(
        (a, b) => a.localeCompare(b, undefined, { numeric: true })
      ).join("::");

      directedEdgeByPair.set(pairKey, { source, target });
    }
  }

  const visited = new Set();
  const components = [];

  for (const start of adjacency.keys()) {
    if (visited.has(start)) continue;

    const stack = [start];
    const component = [];
    visited.add(start);

    while (stack.length) {
      const current = stack.pop();
      component.push(current);

      for (const neighbor of adjacency.get(current) || []) {
        if (!visited.has(neighbor)) {
          visited.add(neighbor);
          stack.push(neighbor);
        }
      }
    }

    component.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    components.push(component);
  }

  components.sort(
    (a, b) =>
      b.length - a.length ||
      a[0].localeCompare(b[0], undefined, { numeric: true })
  );

  const largestComponent = Math.max(
    0,
    ...components.map((component) => component.length)
  );

  // Use the component grid only when it meaningfully improves readability.
  // A large, connected network continues to use the COSE force-directed layout.
  if (components.length < 20 || largestComponent > 3) {
    return null;
  }

  const canvasWidth = Math.max(Number(width) || 0, 480);
  const canvasHeight = Math.max(Number(height) || 0, 460);

  // Match the grid's aspect ratio to the actual graph canvas.
  const columns = Math.max(
    1,
    Math.ceil(Math.sqrt(components.length * (canvasWidth / canvasHeight)) * 0.70)
  );
  const rows = Math.ceil(components.length / columns);
  const cellWidth = canvasWidth / columns;
  const cellHeight = canvasHeight / rows;

  const positions = new Map();

  components.forEach((component, index) => {
    const column = index % columns;
    const row = Math.floor(index / columns);
    const centerX = (column + 0.5) * cellWidth;
    const centerY = (row + 0.5) * cellHeight;

    if (component.length === 1) {
      positions.set(component[0], { x: centerX, y: centerY });
      return;
    }

    if (component.length === 2) {
      // Display transaction direction: source on the left, target on the right.
      const offset = Math.min(cellWidth * 0.30, cellHeight * 0.55, 18);

      const pairKey = [...component].sort(
        (a, b) => a.localeCompare(b, undefined, { numeric: true })
      ).join("::");

      const direction = directedEdgeByPair.get(pairKey);
      const leftId = direction?.source ?? component[0];
      const rightId = direction?.target ?? component[1];

      positions.set(leftId, { x: centerX - offset, y: centerY });
      positions.set(rightId, { x: centerX + offset, y: centerY });

      return;
    }

    // Small three-node components are arranged as compact triangles.
    const radius = Math.min(cellWidth, cellHeight) * 0.27;

    component.forEach((id, nodeIndex) => {
      const angle =
        -Math.PI / 2 + (2 * Math.PI * nodeIndex) / component.length;

      positions.set(id, {
        x: centerX + Math.cos(angle) * radius,
        y: centerY + Math.sin(angle) * radius,
      });
    });
  });

  return positions;
}

function GraphPage() {
  const [draft, setDraft] = useState({
    model: "xgboost",
    limit: "300",
    min_score: "0",
    step_min: "",
    step_max: "",
  });

  const [applied, setApplied] = useState({
    model: "xgboost",
    limit: "300",
    min_score: "0",
    step_min: "",
    step_max: "",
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

    const componentPositions = buildComponentGridPositions(
      nodes,
      edges,
      containerRef.current.clientWidth,
      containerRef.current.clientHeight
    );

    const graphLayout = componentPositions
      ? {
          name: "preset",
          positions: (node) => componentPositions.get(node.id()),
          fit: true,
          padding: 34,
        }
      : {
          name: "cose",
          animate: true,
          animationDuration: 1250,
          animationEasing: "ease-out",
          fit: true,
          padding: 38,
          nodeRepulsion: 6500,
          idealEdgeLength: 78,
          componentSpacing: 115,
          gravity: 0.25,
          numIter: 650,
          randomize: true,
        };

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
            label: "",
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
          selector: "node.hovered, node.inspected",
          style: {
            label: "data(label)",
            width: 25,
            height: 25,
            "font-size": 9,
            "font-weight": 700,
            "border-color": "#e9fbff",
            "border-width": 3,
            "text-outline-color": "#07131e",
            "text-outline-width": 3,
            "z-index": 999,
          },
        },
        {
          selector: "edge",
          style: {
            width: 2,
            "curve-style": "straight",
            "line-color": "#6194a8",
            "target-arrow-color": "#6194a8",
            "target-arrow-shape": "triangle",
            "arrow-scale": 0.9,
            opacity: 0.88,
          },
        },
        {
          selector: "edge.flagged-edge",
          style: {
            "line-color": "#e96c88",
            "target-arrow-color": "#e96c88",
            width: 3,
            opacity: 1,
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
        {
          selector: "node.context-neighbor",
          style: {
            "border-color": "#91baff",
            "border-width": 3,
            "overlay-color": "#739dff",
            "overlay-opacity": 0.10,
            "overlay-padding": 10,
            "z-index": 900,
          },
        },
        {
          selector: "edge.hovered-edge, edge.context-edge",
          style: {
            "line-color": "#c6d8ff",
            "target-arrow-color": "#c6d8ff",
            width: 4,
            opacity: 1,
            "z-index": 1000,
          },
        },
      ],

      layout: graphLayout,

      minZoom: 0.1,
      maxZoom: 3,
      wheelSensitivity: 0.18,
      boxSelectionEnabled: true,
    });

    cy.on("tap", "node", (event) => {
      cy.nodes().removeClass("inspected");
      event.target.addClass("inspected");

      setSelected({
        kind: "node",
        data: { ...event.target.data() },
      });
    });

    cy.on("tap", "edge", (event) => {
      cy.nodes().removeClass("inspected");

      setSelected({
        kind: "edge",
        data: { ...event.target.data() },
      });
    });

    cy.on("mouseover", "node", (event) => {
      const node = event.target;
      node.addClass("hovered");
      node.neighborhood("node").addClass("context-neighbor");
      node.connectedEdges().addClass("context-edge");
    });

    cy.on("mouseout", "node", (event) => {
      const node = event.target;
      node.removeClass("hovered");
      node.neighborhood("node").removeClass("context-neighbor");
      node.connectedEdges().removeClass("context-edge");
    });

    cy.on("mouseover", "edge", (event) => {
      event.target.addClass("hovered-edge");
      event.target.connectedNodes().addClass("context-neighbor");
    });

    cy.on("mouseout", "edge", (event) => {
      event.target.removeClass("hovered-edge");
      event.target.connectedNodes().removeClass("context-neighbor");
    });

    cy.on("tap", (event) => {
      if (event.target === cy) {
        cy.nodes().removeClass("inspected");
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

    setApplied({ ...draft });
  };

  const selectedModelInfo = summary?.models?.[applied.model];
  const count = network?.count || {};

  const selectedModelThreshold = Number(network?.selected_model_threshold);
  const selectedEdgeScore = selected?.kind === "edge"
    ? Number(selected.data.selected_model_score)
    : NaN;
  const selectedEdgeScoreWidth = scoreWidth(selectedEdgeScore);
  const selectedThresholdWidth = scoreWidth(selectedModelThreshold);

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
            Explore the validation transaction network through pseudonymized account nodes and stored model-risk predictions.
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
            The graph uses stored validation predictions. Account identifiers are pseudonymized in this public view. GraphSAGE scores are stored research predictions, not live inference.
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
          <span className="context-label">NETWORK IDENTITY</span>
          <strong>Pseudonymized entities</strong>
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
          label="Ground-truth access"
          value="Restricted"
          detail="Individual labels withheld"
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
            <span><i className="graph-legend-edge" /> Transaction direction</span>
            <span><i className="graph-legend-risk" /> Flagged endpoint</span>
            <span><i className="graph-legend-flagged-edge" /> Flagged transaction</span>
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

              <div className="graph-pseudonym-note">
                <Shield size={14} />
                <span>Entity IDs are pseudonymized. Select a node to inspect its relationships in this network.</span>
              </div>
            </div>
          )}

          {selected?.kind === "edge" && (
            <div className="graph-selection-content graph-edge-detail">

              <div className="edge-identity-block">
                <span className="eyebrow">TRANSACTION EDGE</span>
                <h3 className="selected-node-title">
                  Transaction #{identifier(selected.data.id)}
                </h3>

                <div className="edge-direction">
                  <div>
                    <small>SOURCE ACCOUNT</small>
                    <strong>Node {identifier(selected.data.source)}</strong>
                  </div>
                  <ArrowLeftRight size={18} />
                  <div>
                    <small>TARGET ACCOUNT</small>
                    <strong>Node {identifier(selected.data.target)}</strong>
                  </div>
                </div>
              </div>

              <section className={`edge-risk-card ${selected.data.flagged ? "is-flagged" : "is-clear"}`}>
                <div className="edge-risk-top">
                  <div>
                    <span className="edge-section-label">SELECTED-MODEL SCORE</span>
                    <strong className="edge-risk-value">
                      {probability(selected.data.selected_model_score)}
                    </strong>
                  </div>
                  <span className={`decision-pill ${selected.data.flagged ? "decision-flagged" : "decision-clear"}`}>
                    {selected.data.flagged ? "Flagged" : "Not flagged"}
                  </span>
                </div>

                <div className="edge-threshold-track">
                  <div
                    className="edge-threshold-fill"
                    style={{ width: selectedEdgeScoreWidth }}
                  />
                  {Number.isFinite(selectedModelThreshold) && (
                    <span
                      className="edge-threshold-marker"
                      style={{ left: selectedThresholdWidth }}
                      title={`Decision threshold: ${probability(selectedModelThreshold)}`}
                    />
                  )}
                </div>

                <div className="edge-threshold-labels">
                  <span>0%</span>
                  <span>
                    Decision threshold: {probability(selectedModelThreshold)}
                  </span>
                  <span>100%</span>
                </div>

                <p>
                  {applied.model === "graphsage"
                    ? "GraphSAGE research score. This score is not separately calibrated."
                    : "Platt-calibrated XGBoost probability. The operating threshold was frozen before final evaluation."}
                </p>
              </section>

              <section className="edge-facts-section">
                <div className="edge-section-heading">
                  <span className="edge-section-label">TRANSACTION CONTEXT</span>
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
                    <strong>{Number.isFinite(Number(selected.data.amount_log1p))
                      ? Number(selected.data.amount_log1p).toFixed(4)
                      : "—"}</strong>
                  </div>
                </div>

                <p className="graph-detail-note">
                  The amount shown is a log-transformed model feature, not a raw
                  monetary amount or currency value.
                </p>
              </section>

              <section className="score-breakdown edge-model-section">
                <div className="score-breakdown-head">
                  <h4>Model score comparison</h4>
                  <span>Separate model outputs</span>
                </div>

                <div className="score-bar-row">
                  <div className="score-bar-label">
                    <span>Raw XGBoost</span>
                    <strong>{probability(selected.data.xgb_raw_probability)}</strong>
                  </div>
                  <div className="score-bar-track">
                    <i className="score-bar-raw" style={{ width: scoreWidth(selected.data.xgb_raw_probability) }} />
                  </div>
                </div>

                <div className="score-bar-row">
                  <div className="score-bar-label">
                    <span>Calibrated XGBoost</span>
                    <strong>{probability(selected.data.xgb_calibrated_probability)}</strong>
                  </div>
                  <div className="score-bar-track">
                    <i className="score-bar-calibrated" style={{ width: scoreWidth(selected.data.xgb_calibrated_probability) }} />
                  </div>
                </div>

                <div className="score-bar-row">
                  <div className="score-bar-label">
                    <span>GraphSAGE research score</span>
                    <strong>{probability(selected.data.graphsage_probability)}</strong>
                  </div>
                  <div className="score-bar-track">
                    <i className="score-bar-graphsage" style={{ width: scoreWidth(selected.data.graphsage_probability) }} />
                  </div>
                </div>

                <p className="graph-detail-note">
                  GraphSAGE is a complementary research model. Its scores are
                  not separately calibrated and should not be treated as directly
                  equivalent to calibrated XGBoost probabilities.
                </p>
              </section>

              <section className="edge-evidence-card">
                <span className="edge-section-label">
                  RETROSPECTIVE VALIDATION EVIDENCE
                </span>

                <div className="edge-evidence-row">
                  <div>
                    <strong>Ground-truth status</strong>
                    <span>Not exposed in the public graph</span>
                  </div>
                  <span className="label-pill label-withheld">Withheld</span>
                </div>

                <p>
                  Model scores are available for investigation. Individual validation outcomes
                  remain private to the research evaluation artifacts.
                </p>
              </section>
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
  const calibrated = metrics.platt_calibrated || {};
  const threshold = operating.threshold ?? model?.threshold_policy?.threshold;
  const policyRows = [
    ["Final test used to train the model", policy.test_used_for_training],
    ["Final test used to fit calibration", policy.test_used_for_calibration],
    ["Final test used to choose threshold", policy.test_used_for_threshold_selection],
    ["Final test used for model selection", policy.test_used_for_model_selection],
    ["Threshold modified after final test", policy.threshold_changed_after_test],
  ];

  return (
    <div className="page-content soc-governance-page">
      <div className="page-intro">
        <div>
          <div className="eyebrow"><span className="eyebrow-dot" /> MODEL TRUST & EVALUATION</div>
          <h2>How the risk model works</h2>
          <p>A readable view of the selected model, probability calibration, decision policy and research evidence.</p>
        </div>
        <span className="status-chip status-frozen"><CheckCircle2 size={13} /> FINAL TEST EVALUATED</span>
      </div>

      <section className="soc-governance-hero">
        <div className="soc-governance-mark"><Cpu size={25} /></div>
        <div className="soc-governance-title">
          <span className="soc-overline">PRIMARY TABULAR CLASSIFIER</span>
          <h3>{model?.selected_model || "XGBoost eta 0.05"}</h3>
          <p>Gradient-boosted decision trees with Platt probability calibration.</p>
        </div>
        <div className="soc-governance-stat"><strong>{number(model?.boosted_rounds || 175)}</strong><span>Boosting rounds</span></div>
        <div className="soc-governance-stat"><strong>{number(model?.feature_count || 26)}</strong><span>Model features</span></div>
      </section>

      <section className="soc-pipeline">
        <div className="soc-section-heading"><span className="soc-overline">DECISION PIPELINE</span><h3>From model input to review signal</h3><p>Each stage has a distinct role; the model output is not a confirmed fraud verdict.</p></div>
        <div className="soc-pipeline-steps">
          <article><b>01</b><span className="soc-pipeline-icon"><Database size={18}/></span><strong>Engineered inputs</strong><p>21 numeric features already prepared using the research preprocessing contract, plus transaction type.</p></article>
          <i className="soc-pipeline-link" />
          <article><b>02</b><span className="soc-pipeline-icon"><Brain size={18}/></span><strong>XGBoost model</strong><p>175 boosting rounds estimate a raw transaction fraud score from the supplied features.</p></article>
          <i className="soc-pipeline-link" />
          <article><b>03</b><span className="soc-pipeline-icon"><SlidersHorizontal size={18}/></span><strong>Platt calibration</strong><p>A validation-fitted calibration model maps the raw score to a calibrated probability.</p></article>
          <i className="soc-pipeline-link" />
          <article><b>04</b><span className="soc-pipeline-icon"><ShieldCheck size={18}/></span><strong>Frozen threshold</strong><p>A validation-selected threshold produces a review flag. A human must assess any real-world case independently.</p></article>
        </div>
      </section>

      <div className="metric-grid soc-governance-metrics">
        <MetricCard icon={Target} label="PR-AUC" value={Number(calibrated.average_precision_pr_auc || 0).toFixed(4)} detail="Precision-recall ranking quality" accent="violet" />
        <MetricCard icon={Activity} label="ROC-AUC" value={Number(calibrated.roc_auc || 0).toFixed(4)} detail="Ranking discrimination" accent="cyan" />
        <MetricCard icon={CheckCircle2} label="Precision" value={percent(operating.precision)} detail="At the frozen threshold" accent="green" />
        <MetricCard icon={Gauge} label="Recall" value={percent(operating.recall)} detail="At the frozen threshold" accent="amber" />
      </div>

      <div className="content-grid content-grid-main">
        <Panel title="Operating policy" subtitle="The decision threshold was selected on validation steps 351–377, then frozen before the final test.">
          <div className="soc-governance-threshold">
            <div><span>FROZEN REVIEW THRESHOLD</span><strong>{Number(threshold || 0).toFixed(6)}</strong><small>{percent(threshold)} calibrated probability</small></div>
            <span className="status-chip status-frozen"><LockKeyhole size={13}/> LOCKED FOR TEST</span>
          </div>
          <div className="operating-grid">
            <div><span>F1 score</span><strong>{Number(operating.f1 || 0).toFixed(4)}</strong></div>
            <div><span>True positives</span><strong>{number(operating.true_positives)}</strong></div>
            <div><span>False positives</span><strong>{number(operating.false_positives)}</strong></div>
            <div><span>True negatives</span><strong>{number(operating.true_negatives)}</strong></div>
            <div><span>False negatives</span><strong>{number(operating.false_negatives)}</strong></div>
            <div><span>Brier score</span><strong>{Number(calibrated.brier_score || 0).toFixed(5)}</strong></div>
          </div>
        </Panel>

        <Panel title="Calibration" subtitle="Why the displayed probability differs from the raw model output.">
          <div className="soc-calibration-explainer">
            <div className="soc-calibration-step"><span>RAW MODEL OUTPUT</span><strong>Uncalibrated score</strong></div>
            <div className="soc-calibration-arrow"><ChevronRight size={16}/></div>
            <div className="soc-calibration-step"><span>PLATT SCALING</span><strong>Validation-fitted mapping</strong></div>
            <div className="soc-calibration-arrow"><ChevronRight size={16}/></div>
            <div className="soc-calibration-step"><span>PUBLIC RESULT</span><strong>Calibrated probability</strong></div>
          </div>
          <p className="soc-governance-explainer">Calibration improves the interpretability of probability estimates on data similar to the calibration set. It does not guarantee calibration under changing fraud patterns or prevalence.</p>
          <div className="soc-governance-facts">
            <span>Calibration method <b>{model?.calibration_parameters?.method || "Platt scaling"}</b></span>
            <span>Final test rows <b>{number(metrics.test_rows)}</b></span>
            <span>Test fraud prevalence <b>{percent(metrics.fraud_prevalence, 4)}</b></span>
          </div>
        </Panel>
      </div>

      <Panel title="Evaluation independence" subtitle="These checks document how the final held-out test set was protected during model selection.">
        <div className="soc-policy-checks">
          {policyRows.map(([label, value]) => (
            <div className="soc-policy-check" key={label}>
              <span>{label}</span>
              <strong className={value === false ? "passed" : "review"}>
                {value === false ? <><CheckCircle2 size={14}/> No</> : <><AlertTriangle size={14}/> Yes / review</>}
              </strong>
            </div>
          ))}
        </div>
      </Panel>

      <Panel title="Known limitations" subtitle="Read these before using or presenting any model output.">
        <div className="soc-limitation-list">
          {limitations.map((item, index) => <div key={index}><AlertTriangle size={14}/><span>{item}</span></div>)}
          <div><Info size={14}/><span>The public score endpoint requires fully engineered model inputs. It does not calculate account history from raw transaction records.</span></div>
          <div><Info size={14}/><span>There is no live-bank integration, customer login, account balance feed or persistent analyst case database in this public demo.</span></div>
        </div>
      </Panel>
    </div>
  );
}

function InvestigationWorkbenchPage({ threshold }) {
  const [activeTab, setActiveTab] = useState("queue");
  const [activeInsight, setActiveInsight] = useState("flagged");
  const [draft, setDraft] = useState({
    flagged_only: true,
    min_probability: "",
    step: "",
  });

  const [applied, setApplied] = useState({
    flagged_only: true,
    min_probability: "",
    step: "",
  });

  const [rows, setRows] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [statuses, setStatuses] = useState({});
  const [notes, setNotes] = useState({});

  const thresholdValue =
    threshold === null || threshold === undefined ? NaN : Number(threshold);

  const thresholdLabel = Number.isFinite(thresholdValue)
    ? probability(thresholdValue)
    : "Not available";

  const loadQueue = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      const params = {
        limit: 100,
        flagged_only: applied.flagged_only,
      };

      if (applied.min_probability !== "") {
        params.min_probability = Number(applied.min_probability);
      }

      if (applied.step !== "") {
        params.step = Number(applied.step);
      }

      const response = await api.get("/api/v1/transactions", { params });
      setRows(response.data.records || []);
    } catch (err) {
      setRows([]);
      setError(
        err.response?.data?.detail ||
        "Unable to retrieve investigation records. Check the API connection."
      );
    } finally {
      setLoading(false);
    }
  }, [applied]);

  useEffect(() => {
    loadQueue();
  }, [loadQueue]);

  useEffect(() => {
    setSelectedId((current) => {
      const stillExists = rows.some(
        (row) => String(row.test_row_index) === String(current)
      );

      if (stillExists) return current;
      return rows.length ? String(rows[0].test_row_index) : null;
    });
  }, [rows]);

  const selected = rows.find(
    (row) => String(row.test_row_index) === String(selectedId)
  );

  const flaggedCount = rows.filter((row) => row.flagged).length;
  const averageRisk = rows.length
    ? rows.reduce((sum, row) => sum + Number(row.calibrated_probability || 0), 0) / rows.length
    : 0;
  const aboveThresholdCount = Number.isFinite(thresholdValue)
    ? rows.filter((row) => Number(row.calibrated_probability) >= thresholdValue).length
    : flaggedCount;
  const flaggedShare = rows.length ? flaggedCount / rows.length : 0;
  const insightDetails = {
    records: {
      title: "Records in this queue",
      value: number(rows.length),
      summary: "The number of rows returned by the current transaction API filter.",
      interpretation: "This is a bounded view (up to 100 rows), not a count of all open cases or transactions in the dataset.",
      scope: "Current queue response and active filters.",
    },
    flagged: {
      title: "Model-flagged records",
      value: number(flaggedCount),
      summary: "Rows in the loaded queue whose calibrated score meets the model's frozen operating threshold.",
      interpretation: "A model flag is a review signal. It is not proof of fraud, a confirmed incident, or an instruction to block an account.",
      scope: "Loaded queue only; filter settings can change this number.",
    },
    average: {
      title: "Average calibrated risk",
      value: percent(averageRisk, 3),
      summary: "The arithmetic mean of calibrated XGBoost probabilities across the currently loaded rows.",
      interpretation: "This summarizes the risk scores in this bounded queue. It is not a population-wide fraud rate or probability that the entire dataset is fraudulent.",
      scope: "Current queue response only.",
    },
    threshold: {
      title: "Frozen review threshold",
      value: thresholdLabel,
      summary: "The probability threshold selected on validation steps 351–377 before final test evaluation.",
      interpretation: "Rows at or above this value are flagged by the frozen policy. The threshold is an experimental operating point, not a universal safe/unsafe boundary.",
      scope: "Selected XGBoost evaluation policy.",
    },
  };
  const activeInsightData = insightDetails[activeInsight] || insightDetails.flagged;

  const handleApply = (event) => {
    event.preventDefault();

    if (
      draft.min_probability !== "" &&
      (
        !Number.isFinite(Number(draft.min_probability)) ||
        Number(draft.min_probability) < 0 ||
        Number(draft.min_probability) > 1
      )
    ) {
      setError("Minimum probability must be between 0 and 1.");
      return;
    }

    if (draft.step !== "" && (!/^\d+$/.test(draft.step) || Number(draft.step) < 1)) {
      setError("Enter a valid positive simulation step.");
      return;
    }

    setApplied({ ...draft });
  };

  const selectedKey = selected ? String(selected.test_row_index) : "";
  const selectedStatus = selected
    ? statuses[selectedKey] || "New"
    : "New";

  const selectedNote = selected
    ? notes[selectedKey] || ""
    : "";

  const setSelectedStatus = (value) => {
    if (!selected) return;

    setStatuses((current) => ({
      ...current,
      [selectedKey]: value,
    }));
  };

  const setSelectedNote = (value) => {
    if (!selected) return;

    setNotes((current) => ({
      ...current,
      [selectedKey]: value,
    }));
  };

  const retrospectiveOutcome = "Withheld";

  return (
    <div className="page-content workbench-page">

      <div className="workbench-intro">
        <div>
          <div className="eyebrow">
            <span className="eyebrow-dot" />
            FINANCIAL CRIME OPERATIONS
          </div>
          <h2>Investigation Workbench</h2>
          <p>
            Prioritize high-risk records, inspect model evidence and maintain
            a working review status.
          </p>
        </div>

        <div className="workbench-source-tag">
          <Database size={14} />
          FINAL TEST DATASET
        </div>
      </div>

      <div className="notice-bar notice-neutral workbench-data-notice">
        <AlertTriangle size={17} />
        <div>
          <strong>Retrospective research environment</strong>
          <span>
            These are synthetic held-out test records, not live banking transactions. Individual ground-truth labels are withheld from this public workspace.
          </span>
        </div>
      </div>

      {error && (
        <div className="api-error">
          <AlertTriangle size={16} />
          <span>{error}</span>
          <button onClick={loadQueue}>
            <RefreshCw size={14} /> Retry
          </button>
        </div>
      )}

      <div className="metric-grid workbench-metrics">
        <ClickableMetricCard icon={Database} label="Records loaded" value={number(rows.length)} detail="Current bounded queue" accent="cyan" onClick={() => { setActiveInsight("records"); setActiveTab("insights"); }} />
        <ClickableMetricCard icon={ShieldAlert} label="Model flagged" value={number(flaggedCount)} detail="Within the loaded queue" accent="rose" onClick={() => { setActiveInsight("flagged"); setActiveTab("insights"); }} />
        <ClickableMetricCard icon={Gauge} label="Average queue risk" value={percent(averageRisk, 2)} detail="Mean calibrated probability" accent="violet" onClick={() => { setActiveInsight("average"); setActiveTab("insights"); }} />
        <ClickableMetricCard icon={Target} label="Frozen threshold" value={thresholdLabel} detail="Validation-selected policy" accent="amber" onClick={() => { setActiveInsight("threshold"); setActiveTab("insights"); }} />
      </div>
      <div className="soc-workbench-tabs" role="tablist" aria-label="Investigation workspace sections">
        <button role="tab" aria-selected={activeTab === "queue"} className={activeTab === "queue" ? "active" : ""} onClick={() => setActiveTab("queue")}><Search size={14}/> Queue</button>
        <button role="tab" aria-selected={activeTab === "insights"} className={activeTab === "insights" ? "active" : ""} onClick={() => setActiveTab("insights")}><Activity size={14}/> Insights</button>
        <button role="tab" aria-selected={activeTab === "guide"} className={activeTab === "guide" ? "active" : ""} onClick={() => setActiveTab("guide")}><BookOpen size={14}/> How to use</button>
      </div>
      {activeTab === "queue" && (
        <div className="soc-workbench-queue-view">
      <Panel
        title="Queue filters"
        subtitle="The API returns up to 100 records, ordered by calibrated probability descending."
        action={<span className="panel-tag">RISK-RANKED</span>}
      >
        <form className="workbench-filter-form" onSubmit={handleApply}>
          <label className="filter-field">
            <span>Minimum calibrated probability</span>
            <input
              type="number"
              min="0"
              max="1"
              step="0.01"
              placeholder="No minimum"
              value={draft.min_probability}
              onChange={(event) =>
                setDraft({ ...draft, min_probability: event.target.value })
              }
            />
          </label>

          <label className="filter-field">
            <span>Simulation step</span>
            <input
              type="number"
              min="1"
              placeholder="Any step"
              value={draft.step}
              onChange={(event) =>
                setDraft({ ...draft, step: event.target.value })
              }
            />
          </label>

          <label className="check-field workbench-flag-filter">
            <input
              type="checkbox"
              checked={draft.flagged_only}
              onChange={(event) =>
                setDraft({ ...draft, flagged_only: event.target.checked })
              }
            />
            Flagged only
          </label>

          <div className="workbench-filter-actions">
            <button className="button-primary" type="submit" disabled={loading}>
              <SlidersHorizontal size={15} />
              Apply filters
            </button>

            <button
              className="button-secondary"
              type="button"
              onClick={() => {
                const reset = {
                  flagged_only: true,
                  min_probability: "",
                  step: "",
                };
                setDraft(reset);
                setApplied(reset);
              }}
            >
              Reset
            </button>

            <button
              className="button-secondary"
              type="button"
              onClick={loadQueue}
              disabled={loading}
            >
              <RefreshCw size={14} className={loading ? "spin" : ""} />
              Refresh
            </button>
          </div>
        </form>
      </Panel>

      <div className="workbench-layout">

        <Panel
          title="Priority queue"
          subtitle="Select a record to inspect its model prediction and validation evidence."
          className="workbench-queue-panel"
          action={
            <span className="panel-tag">
              {number(rows.length)} LOADED
            </span>
          }
        >
          {loading && (
            <div className="loading-line">
              <span className="spinner" /> Loading risk-ranked records…
            </div>
          )}

          {!loading && rows.length === 0 && (
            <EmptyState
              title="No matching records"
              detail="Adjust the filters or disable flagged-only filtering."
            />
          )}

          {!loading && rows.length > 0 && (
            <div className="workbench-queue-list">
              {rows.map((row, index) => {
                const key = String(row.test_row_index);
                const active = key === selectedId;
                const status = statuses[key] || "New";

                return (
                  <button
                    type="button"
                    key={key}
                    className={`workbench-queue-item ${active ? "active" : ""}`}
                    onClick={() => setSelectedId(key)}
                  >
                    <div className="workbench-queue-top">
                      <div className="workbench-queue-id">
                        <span className="workbench-rank">
                          {String(index + 1).padStart(2, "0")}
                        </span>
                        <strong>Record #{identifier(row.test_row_index)}</strong>
                      </div>

                      <span className={`risk-pill ${riskClass(row.calibrated_probability)}`}>
                        {probability(row.calibrated_probability)}
                      </span>
                    </div>

                    <div className="workbench-queue-bottom">
                      <span>Step {number(row.step)}</span>
                      <span className={row.flagged ? "workbench-flagged" : "workbench-clear"}>
                        {row.flagged ? "Model flagged" : "Not flagged"}
                      </span>
                      <span className="workbench-local-status">{status}</span>
                    </div>

                    <div className="workbench-queue-track">
                      <i style={{ width: scoreWidth(row.calibrated_probability) }} />
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          <div className="workbench-queue-footnote">
            Showing the API response only. This is a bounded queue, not
            a count of all pending investigations.
          </div>
        </Panel>

        <Panel
          title="Investigation detail"
          subtitle="Model output, transaction metadata and review annotations."
          className="workbench-detail-panel"
          action={<span className="panel-tag">SELECTED RECORD</span>}
        >
          {!selected && (
            <div className="workbench-empty-detail">
              <div className="selection-icon"><Search size={22} /></div>
              <strong>Select a queue record</strong>
              <span>Choose a transaction from the priority queue to inspect its evidence.</span>
            </div>
          )}

          {selected && (
            <div className="workbench-detail-content">

              <div className="workbench-detail-heading">
                <div>
                  <span className="eyebrow">RETROSPECTIVE TEST RECORD</span>
                  <h3>#{identifier(selected.test_row_index)}</h3>
                  <span>Simulation step {number(selected.step)}</span>
                </div>

                <span className={`decision-pill ${selected.flagged ? "decision-flagged" : "decision-clear"}`}>
                  {selected.flagged ? "Flagged" : "Not flagged"}
                </span>
              </div>

              <section className={`workbench-risk-box ${selected.flagged ? "is-flagged" : ""}`}>
                <span className="edge-section-label">CALIBRATED XGBOOST PROBABILITY</span>
                <strong>{probability(selected.calibrated_probability)}</strong>

                <div className="edge-threshold-track">
                  <div
                    className="edge-threshold-fill"
                    style={{ width: scoreWidth(selected.calibrated_probability) }}
                  />
                  {Number.isFinite(thresholdValue) && (
                    <i
                      className="edge-threshold-marker"
                      style={{ left: scoreWidth(thresholdValue) }}
                    />
                  )}
                </div>

                <div className="edge-threshold-labels">
                  <span>0%</span>
                  <span>Frozen threshold: {thresholdLabel}</span>
                  <span>100%</span>
                </div>
              </section>

              <section className="workbench-facts">
                <div>
                  <span>Raw XGBoost</span>
                  <strong>{probability(selected.raw_probability)}</strong>
                </div>
                <div>
                  <span>Calibrated XGBoost</span>
                  <strong>{probability(selected.calibrated_probability)}</strong>
                </div>
                <div>
                  <span>Simulation step</span>
                  <strong>{number(selected.step)}</strong>
                </div>
                <div>
                  <span>Dataset</span>
                  <strong>Final test</strong>
                </div>
              </section>

              <section className="workbench-review-section">
                <div className="edge-section-label">ANALYST REVIEW · SESSION ONLY</div>

                <label className="filter-field">
                  <span>Review status</span>
                  <select
                    value={selectedStatus}
                    onChange={(event) => setSelectedStatus(event.target.value)}
                  >
                    <option value="New">New</option>
                    <option value="Reviewing">In review</option>
                    <option value="Escalated">Escalated</option>
                    <option value="Closed">Closed</option>
                  </select>
                </label>

                <label className="filter-field">
                  <span>Analyst notes</span>
                  <textarea
                    rows="4"
                    placeholder="Add a working note for this record…"
                    value={selectedNote}
                    onChange={(event) => setSelectedNote(event.target.value)}
                  />
                </label>

                <p className="graph-detail-note">
                  Review status and notes are held in React session state only.
                  They are not saved to the backend or persisted after leaving
                  this page or reloading the application.
                </p>
              </section>

              <section className="workbench-evidence">
                <span className="edge-section-label">RETROSPECTIVE VALIDATION EVIDENCE</span>

                <div className="workbench-evidence-row">
                  <span>Ground-truth label</span>
                  <span className="label-pill label-withheld">Withheld</span>
                </div>

                <div className="workbench-evidence-row">
                  <span>Retrospective classification</span>
                  <strong>{retrospectiveOutcome}</strong>
                </div>

                <p>
                  Individual ground-truth labels are withheld from the public interface. Review status and notes are temporary browser-session annotations.
                </p>
              </section>
            </div>
          )}
        </Panel>

      </div>
        </div>
      )}
      {activeTab === "insights" && (
        <div className="soc-investigation-insights">
          <div className="soc-insight-card-grid">
            <ClickableMetricCard icon={Database} label="Records loaded" value={number(rows.length)} detail="Current API response" accent="cyan" onClick={() => setActiveInsight("records")} />
            <ClickableMetricCard icon={ShieldAlert} label="Model flagged" value={number(flaggedCount)} detail={percent(flaggedShare)} accent="rose" onClick={() => setActiveInsight("flagged")} />
            <ClickableMetricCard icon={Gauge} label="Average risk score" value={percent(averageRisk, 2)} detail="Loaded rows only" accent="violet" onClick={() => setActiveInsight("average")} />
            <ClickableMetricCard icon={Target} label="Frozen threshold" value={thresholdLabel} detail="Validation-selected" accent="amber" onClick={() => setActiveInsight("threshold")} />
          </div>
          <div className="content-grid content-grid-main soc-insight-detail-grid">
            <Panel title={activeInsightData.title} subtitle="Select any insight card to change this explanation.">
              <div className="soc-insight-detail-value">{activeInsightData.value}</div>
              <p>{activeInsightData.summary}</p>
              <div className="soc-insight-explanation"><strong>Interpretation</strong><span>{activeInsightData.interpretation}</span></div>
              <div className="soc-insight-explanation"><strong>Scope</strong><span>{activeInsightData.scope}</span></div>
              <button className="button-secondary" onClick={() => setActiveTab("queue")}><Search size={14}/> Return to queue</button>
            </Panel>
            <Panel title="Queue snapshot" subtitle="Descriptive statistics calculated from the current bounded API response.">
              <div className="soc-queue-stats">
                <div><span>Rows loaded</span><strong>{number(rows.length)}</strong></div>
                <div><span>Flagged share</span><strong>{percent(flaggedShare)}</strong></div>
                <div><span>Above threshold</span><strong>{number(aboveThresholdCount)}</strong></div>
                <div><span>Mean calibrated score</span><strong>{percent(averageRisk, 3)}</strong></div>
              </div>
              <p className="soc-scope-note">These summaries describe only the current queue response. They are not global dataset counts, live monitoring statistics or confirmed incident totals.</p>
            </Panel>
          </div>
        </div>
      )}
      {activeTab === "guide" && (
        <div className="soc-workbench-guide">
          <Panel title="A safe investigation workflow" subtitle="Use the workbench to learn how a model-review queue can be structured.">
            <div className="soc-guide-flow">
              <article><b>01</b><strong>Filter the sample queue</strong><p>Use minimum score and simulation step filters to narrow the held-out synthetic records.</p></article>
              <article><b>02</b><strong>Select a record</strong><p>Review raw and calibrated model scores, threshold distance and the model's flag.</p></article>
              <article><b>03</b><strong>Record a temporary review note</strong><p>Change the status or add a note for the current browser session. It is not saved to a server.</p></article>
              <article><b>04</b><strong>Escalate only with independent evidence</strong><p>A model score is not a verdict. Real investigations require verified records, proper authority and human review.</p></article>
            </div>
            <div className="soc-research-note"><AlertTriangle size={16}/><div><strong>Demo limitation</strong><p>This is not a live bank alert queue. The interface does not connect to customer accounts or persist analyst cases.</p></div></div>
          </Panel>
        </div>
      )}
    </div>
  );
}


function InfrastructurePage() {
  const [measurement, setMeasurement] = useState({
    loading: true,
    status: "checking",
    roundTripMs: null,
    checkedAt: null,
    health: null,
    error: "",
  });

  const checkHealth = useCallback(async () => {
    setMeasurement((current) => ({ ...current, loading: true, error: "" }));
    const startedAt = performance.now();
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 60000);

    try {
      const response = await fetch("/api/health", {
        cache: "no-store",
        headers: { Accept: "application/json" },
        signal: controller.signal,
      });
      const payload = await response.json();
      const roundTripMs = performance.now() - startedAt;

      if (!response.ok) {
        throw new Error("Health endpoint returned HTTP " + response.status + ".");
      }

      setMeasurement({
        loading: false,
        status: payload.status === "healthy" ? "healthy" : "degraded",
        roundTripMs,
        checkedAt: new Date().toISOString(),
        health: payload,
        error: "",
      });
    } catch (error) {
      setMeasurement((current) => ({
        ...current,
        loading: false,
        status: "unreachable",
        roundTripMs: null,
        checkedAt: new Date().toISOString(),
        error: error.name === "AbortError"
          ? "The API check timed out. The free service may be waking from an idle period."
          : error.message || "The public health endpoint could not be reached.",
      }));
    } finally {
      window.clearTimeout(timeoutId);
    }
  }, []);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  const assets = Object.entries(measurement.health?.assets || {});
  const readyAssets = assets.filter(([, ready]) => Boolean(ready)).length;
  const healthLabel = measurement.status === "healthy"
    ? "HEALTHY"
    : measurement.status === "degraded"
      ? "DEGRADED"
      : measurement.status === "unreachable"
        ? "UNREACHABLE"
        : "CHECKING";
  const latencyLabel = measurement.roundTripMs === null
    ? "—"
    : measurement.roundTripMs >= 1000
      ? (measurement.roundTripMs / 1000).toFixed(2) + " s"
      : measurement.roundTripMs.toFixed(0) + " ms";
  const checkedLabel = measurement.checkedAt
    ? new Intl.DateTimeFormat("en-IN", {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      }).format(new Date(measurement.checkedAt))
    : "Not checked";
  const currentHost = typeof window !== "undefined" ? window.location.host : "Public deployment";

  return (
    <div className="page-content infra-page">
      <div className="infra-intro">
        <div>
          <div className="infra-kicker"><span /> DEPLOYMENT TOPOLOGY <i /> PUBLIC SERVICE STATUS</div>
          <h2>Global infrastructure</h2>
          <p>Explore where this research application is hosted and measure the response from your browser to its API.</p>
        </div>
        <button className="infra-refresh-button" type="button" onClick={checkHealth} disabled={measurement.loading}>
          <RefreshCw size={14} className={measurement.loading ? "spin" : ""} />
          {measurement.loading ? "CHECKING SERVICE" : "RUN LIVE CHECK"}
        </button>
      </div>

      <div className="infra-status-grid">
        <article className={"infra-stat-card " + measurement.status}>
          <div className="infra-stat-top"><span>API HEALTH</span><Activity size={16} /></div>
          <strong>{healthLabel}</strong>
          <small>{measurement.health?.project || "FraudShield AI API"}</small>
        </article>
        <article className="infra-stat-card">
          <div className="infra-stat-top"><span>YOUR API ROUND-TRIP</span><Wifi size={16} /></div>
          <strong className="infra-mono">{latencyLabel}</strong>
          <small>Measured from this browser</small>
        </article>
        <article className="infra-stat-card">
          <div className="infra-stat-top"><span>HOSTING REGION</span><MapPin size={16} /></div>
          <strong>Singapore</strong>
          <small>Render web service region</small>
        </article>
        <article className="infra-stat-card">
          <div className="infra-stat-top"><span>MODEL ASSETS</span><Server size={16} /></div>
          <strong>{assets.length ? readyAssets + "/" + assets.length : "—"}</strong>
          <small>{assets.length ? "Required files available" : "Awaiting health response"}</small>
        </article>
      </div>

      <div className="infra-main-grid">
        <section className="infra-panel infra-globe-panel">
          <div className="infra-panel-heading">
            <div>
              <span className="infra-overline">GLOBAL CONNECTIVITY NETWORK</span>
              <h3>Singapore hosting topology</h3>
            </div>
            <span className="infra-single-node"><i /> ONE DEPLOYED REGION</span>
          </div>

          <div className="infra-globe-stage infra-globe-stage-v2">
            <div className="infra-sky-stars" aria-hidden="true">
              <i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i /><i />
            </div>
            <div className="infra-globe-aura" aria-hidden="true" />
            <svg className="infra-globe-svg infra-globe-svg-v2" viewBox="0 0 560 500" role="img" aria-label="Luminous global connectivity globe with an identified Render hosting region in Singapore">
              <defs>
                <radialGradient id="infraOceanV2" cx="34%" cy="25%" r="78%">
                  <stop offset="0%" stopColor="#142d5a" />
                  <stop offset="48%" stopColor="#0b1c3d" />
                  <stop offset="82%" stopColor="#071329" />
                  <stop offset="100%" stopColor="#030817" />
                </radialGradient>
                <linearGradient id="infraLandV2" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stopColor="#436eae" />
                  <stop offset="45%" stopColor="#274c87" />
                  <stop offset="100%" stopColor="#162b5b" />
                </linearGradient>
                <radialGradient id="infraRimV2">
                  <stop offset="80%" stopColor="#72d9ff" stopOpacity="0" />
                  <stop offset="94%" stopColor="#4aaeff" stopOpacity=".16" />
                  <stop offset="100%" stopColor="#65cfff" stopOpacity=".56" />
                </radialGradient>
                <linearGradient id="infraShadeV2" x1="0" y1="0" x2="1" y2=".2">
                  <stop offset="0%" stopColor="#030817" stopOpacity=".68" />
                  <stop offset="55%" stopColor="#030817" stopOpacity="0" />
                  <stop offset="100%" stopColor="#030817" stopOpacity=".34" />
                </linearGradient>
                <pattern id="infraDotsV2" width="8" height="8" patternUnits="userSpaceOnUse">
                  <circle cx="1.5" cy="1.5" r=".85" fill="#8edbff" opacity=".44" />
                </pattern>
                <filter id="infraGlowV2" x="-100%" y="-100%" width="300%" height="300%">
                  <feGaussianBlur stdDeviation="4" result="blur" />
                  <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
                </filter>
                <filter id="infraSoftGlowV2" x="-100%" y="-100%" width="300%" height="300%">
                  <feGaussianBlur stdDeviation="13" />
                </filter>
                <clipPath id="infraGlobeClipV2">
                  <circle cx="278" cy="250" r="196" />
                </clipPath>
              </defs>

              <ellipse cx="278" cy="456" rx="176" ry="12" fill="#183a79" opacity=".18" filter="url(#infraSoftGlowV2)" />
              <circle cx="278" cy="250" r="200" fill="#1e4f9b" opacity=".12" filter="url(#infraSoftGlowV2)" />
              <circle cx="278" cy="250" r="196" fill="url(#infraOceanV2)" stroke="#397dbd" strokeWidth="1.15" />
              <g clipPath="url(#infraGlobeClipV2)">
                <circle cx="278" cy="250" r="196" fill="url(#infraRimV2)" />
                <g className="infra-graticule-v2">
                  <ellipse cx="278" cy="250" rx="188" ry="52" />
                  <ellipse cx="278" cy="250" rx="188" ry="103" />
                  <ellipse cx="278" cy="250" rx="188" ry="151" />
                  <ellipse cx="278" cy="250" rx="52" ry="190" />
                  <ellipse cx="278" cy="250" rx="106" ry="190" />
                  <ellipse cx="278" cy="250" rx="154" ry="190" />
                  <path d="M82 250 H474 M90 194 Q278 226 466 194 M90 306 Q278 274 466 306" />
                </g>

                <g className="infra-land-v2">
                  <path d="M92 133 L110 111 136 103 153 112 168 109 188 126 206 132 218 151 210 168 189 174 181 190 162 197 153 216 130 217 115 202 105 181 91 169Z" />
                  <path d="M173 215 L194 220 211 236 218 259 211 282 216 302 204 329 193 356 178 381 164 362 159 338 149 315 153 290 143 270 150 246 160 230Z" />
                  <path d="M244 127 L258 117 276 120 283 132 272 144 255 143Z" />
                  <path d="M238 157 L259 148 278 157 288 175 284 195 270 204 253 192 240 177Z" />
                  <path d="M263 202 L282 196 298 204 308 224 305 249 294 268 287 293 276 317 262 307 251 284 246 260 249 236 240 218Z" />
                  <path d="M285 125 L309 108 336 111 353 124 377 121 398 133 419 132 441 149 456 171 448 189 428 195 412 184 391 190 379 178 355 183 341 171 323 182 307 166 290 158Z" />
                  <path d="M373 192 L395 184 416 195 431 213 421 230 403 233 390 220 376 222 365 208Z" />
                  <path d="M399 287 L420 280 442 292 453 311 441 326 418 325 400 312Z" />
                  <path d="M468 220 L480 217 489 232 481 251 469 245Z" />
                </g>

                <g className="infra-land-dots-v2">
                  <path d="M92 133 L110 111 136 103 153 112 168 109 188 126 206 132 218 151 210 168 189 174 181 190 162 197 153 216 130 217 115 202 105 181 91 169Z" />
                  <path d="M173 215 L194 220 211 236 218 259 211 282 216 302 204 329 193 356 178 381 164 362 159 338 149 315 153 290 143 270 150 246 160 230Z" />
                  <path d="M285 125 L309 108 336 111 353 124 377 121 398 133 419 132 441 149 456 171 448 189 428 195 412 184 391 190 379 178 355 183 341 171 323 182 307 166 290 158Z" />
                  <path d="M263 202 L282 196 298 204 308 224 305 249 294 268 287 293 276 317 262 307 251 284 246 260 249 236 240 218Z" />
                </g>

                <g className="infra-network-arcs-v2">
                  <path d="M126 178 Q252 57 407 276" />
                  <path d="M207 153 Q307 89 407 276" />
                  <path d="M288 189 Q351 148 407 276" />
                  <path d="M443 187 Q461 236 407 276" />
                  <path d="M379 345 Q418 320 407 276" />
                  <path d="M185 278 Q307 184 407 276" />
                  <path d="M306 326 Q361 339 407 276" />
                </g>
                <g className="infra-network-traces-v2">
                  <path d="M126 178 L207 153 L288 189 L407 276" />
                  <path d="M185 278 L306 326 L379 345" />
                  <path d="M443 187 L407 276" />
                </g>
                <g className="infra-network-points-v2">
                  <circle cx="126" cy="178" r="2.4" />
                  <circle cx="207" cy="153" r="2.2" />
                  <circle cx="288" cy="189" r="2.2" />
                  <circle cx="443" cy="187" r="2.4" />
                  <circle cx="379" cy="345" r="2.2" />
                  <circle cx="185" cy="278" r="2.1" />
                  <circle cx="306" cy="326" r="2.1" />
                </g>
                <path className="infra-globe-shade-v2" d="M75 54 H481 V446 H75Z" />
                <path className="infra-route-line-v2" d="M126 178 Q252 57 407 276" />
                <circle className="infra-route-pulse-v2" r="3.6">
                  <animateMotion dur="6.4s" repeatCount="indefinite" path="M126 178 Q252 57 407 276" />
                </circle>
                <circle className="infra-route-pulse-v2 infra-route-pulse-delay" r="2.6">
                  <animateMotion dur="8.2s" begin="-4s" repeatCount="indefinite" path="M185 278 Q307 184 407 276" />
                </circle>
                <circle className="infra-singapore-halo-v2" cx="407" cy="276" r="18" />
                <circle className="infra-singapore-core-v2" cx="407" cy="276" r="5.2" filter="url(#infraGlowV2)" />
                <circle cx="407" cy="276" r="10" fill="none" stroke="#c1eeff" strokeWidth=".7" opacity=".7" />
              </g>

              <circle cx="278" cy="250" r="196" fill="none" stroke="rgba(101,192,255,.48)" strokeWidth="1.2" />
              <path d="M407 276 L439 257 L486 257" fill="none" stroke="#8fcfff" strokeWidth="1.3" strokeDasharray="3 4" />
              <rect x="435" y="237" width="111" height="42" rx="7" fill="#081329" stroke="#426ba8" />
              <text x="445" y="253" fill="#9bdcff" fontSize="8" fontWeight="900" letterSpacing="1">SINGAPORE</text>
              <text x="445" y="266" fill="#879cc8" fontSize="7">RENDER REGION</text>
            </svg>
            <div className="infra-globe-caption"><span className="infra-pulse-dot" /> SINGAPORE · PRIMARY HOSTING NODE</div>
          </div>
          <div className="infra-globe-legend">
            <span><i className="infra-legend-server" /> Confirmed Render region</span>
            <span><i className="infra-legend-path" /> Illustrative connectivity paths</span>
            <span><i className="infra-legend-grid" /> Globe latitude / longitude grid</span>
          </div>
        </section>

        <section className="infra-panel infra-service-panel">
          <div className="infra-panel-heading">
            <div><span className="infra-overline">DEPLOYMENT DETAILS</span><h3>Live service footprint</h3></div>
            <Server size={17} />
          </div>
          <div className="infra-service-list">
            <div><span>Platform</span><strong>Render</strong></div>
            <div><span>Region</span><strong>Singapore</strong></div>
            <div><span>Service type</span><strong>Docker web service</strong></div>
            <div><span>Public protocol</span><strong>HTTPS</strong></div>
            <div><span>Current browser host</span><strong className="infra-host-value">{currentHost}</strong></div>
            <div><span>Health endpoint</span><strong className="infra-host-value">/api/health</strong></div>
            <div><span>Last check</span><strong>{checkedLabel}</strong></div>
          </div>
          <div className={"infra-health-note " + measurement.status}>
            {measurement.status === "healthy" ? <CheckCircle2 size={16} /> : <AlertTriangle size={16} />}
            <span>
              {measurement.status === "healthy"
                ? "The API reports healthy and all required deployment assets are present."
                : measurement.status === "degraded"
                  ? "The API responded, but one or more required assets are unavailable."
                  : measurement.status === "unreachable"
                    ? measurement.error
                    : "A live request is being made to the public API health endpoint."}
            </span>
          </div>
        </section>
      </div>

      <section className="infra-panel infra-flow-panel">
        <div className="infra-panel-heading">
          <div><span className="infra-overline">REQUEST PATH</span><h3>How a visitor reaches FraudShield AI</h3></div>
          <span className="infra-flow-caption">One deployment · one region</span>
        </div>
        <div className="infra-flow">
          <article><span className="infra-flow-icon"><Globe size={17} /></span><b>01</b><strong>Visitor browser</strong><small>Opens the public HTTPS address</small></article>
          <span className="infra-flow-arrow">→</span>
          <article><span className="infra-flow-icon"><ShieldCheck size={17} /></span><b>02</b><strong>Public HTTPS</strong><small>Encrypted connection to the service</small></article>
          <span className="infra-flow-arrow">→</span>
          <article><span className="infra-flow-icon"><Server size={17} /></span><b>03</b><strong>Render · Singapore</strong><small>Single deployed Docker web service</small></article>
          <span className="infra-flow-arrow">→</span>
          <article><span className="infra-flow-icon"><Activity size={17} /></span><b>04</b><strong>React + FastAPI</strong><small>Dashboard and API in the application</small></article>
          <span className="infra-flow-arrow">→</span>
          <article><span className="infra-flow-icon"><Database size={17} /></span><b>05</b><strong>Model assets</strong><small>Packaged model, reports and graph data</small></article>
        </div>
      </section>

      {assets.length > 0 && (
        <section className="infra-panel infra-assets-panel">
          <div className="infra-panel-heading">
            <div><span className="infra-overline">BACKEND HEALTH RESPONSE</span><h3>Required model and data assets</h3></div>
            <span className={"infra-asset-summary " + (readyAssets === assets.length ? "ready" : "degraded")}>{readyAssets}/{assets.length} READY</span>
          </div>
          <div className="infra-asset-grid">
            {assets.map(([name, ready]) => (
              <div className="infra-asset-row" key={name}>
                <i className={ready ? "ready" : "missing"} />
                <span>{name.replaceAll("_", " ")}</span>
                <strong>{ready ? "AVAILABLE" : "MISSING"}</strong>
              </div>
            ))}
          </div>
        </section>
      )}

      <div className="infra-footnotes">
        <p><strong>Latency methodology:</strong> the number above is the elapsed time for this browser to send a request to <code>/api/health</code> and receive and parse the response. It includes network transit, browser overhead and server response time; it is not a one-way ping or a pure network measurement. A sleeping free instance may take longer to respond while waking.</p>
        <p><strong>Geography and traffic:</strong> Singapore is the configured Render deployment region. The animated route is illustrative, not a live packet trace. This page does not collect visitor GPS coordinates, infer visitor locations, count worldwide users or claim globally distributed servers.</p>
      </div>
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
  const [graphPreview, setGraphPreview] = useState(null);
  const [topTransactions, setTopTransactions] = useState([]);
  const [transactions, setTransactions] = useState([]);
  const [transactionLoading, setTransactionLoading] = useState(false);
  const [selectedTransaction, setSelectedTransaction] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const [apiError, setApiError] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [guideOpen, setGuideOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [selectedInsight, setSelectedInsight] = useState(null);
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
      ["/api/v1/graph/network?model=xgboost&limit=80&min_score=0", setGraphPreview],
      ["/api/v1/transactions?limit=8", (data) => setTopTransactions(data.records || [])],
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
    <div className="app-shell fs-app-shell soc-app-shell">
      {sidebarOpen && <button className="mobile-backdrop" onClick={() => setSidebarOpen(false)} aria-label="Close menu" />}

      <aside className={`sidebar fs-sidebar soc-sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><Shield size={22} /></div>
          <div className="brand-copy">
            <strong>FRAUD<span>SHIELD</span></strong>
            <small>FINANCIAL CRIME INTELLIGENCE</small>
          </div>
          <button className="mobile-close icon-button" onClick={() => setSidebarOpen(false)}><X size={18} /></button>
        </div>

        <div className="workspace-label">WORKSPACE</div>
        <button type="button" className="workspace-selector soc-workspace-trigger" onClick={() => setGuideOpen(true)} aria-label="About the Fraud Operations research sandbox" title="About this research workspace">
          <div className="workspace-avatar">FS</div>
          <div><strong>Fraud Operations</strong><small>Retrospective sandbox</small></div>
          <ChevronDown size={15} />
        </button>

        {["MONITOR", "INTELLIGENCE", "SYSTEM"].map((group) => (
          <div className="nav-group" key={group}>
            <div className="nav-group-title">{group}</div>
            {NAVIGATION.filter((item) => item.group === group).map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.id}
                  className={`nav-item ${page === item.id ? "active" : ""}`} aria-current={page === item.id ? "page" : undefined} title={item.label} aria-label={item.label}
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

      <div className="main-shell fs-main-shell soc-main-shell">
        <header className="topbar fs-topbar soc-topbar">
          <div className="topbar-left">
            <button className="mobile-menu icon-button" onClick={() => setSidebarOpen((open) => !open)} aria-label={sidebarOpen ? "Collapse navigation" : "Expand navigation"} title={sidebarOpen ? "Collapse navigation" : "Expand navigation"}><Menu size={20} /></button>
            <div className="breadcrumb">Workspace <ChevronRight size={13} /> <strong>{currentMeta.title}</strong></div>
          </div>
          <div className="topbar-right">
            <div className={`api-indicator ${apiHealthy ? "connected" : ""}`}>
              <span /> {apiHealthy ? "SYSTEM ONLINE" : "CONNECTING"}
            </div>
            <span className="topbar-divider" />
            <span className="topbar-date">{new Intl.DateTimeFormat("en-IN", { day: "2-digit", month: "short", year: "numeric" }).format(new Date())}</span>
            <button className="soc-help-trigger" onClick={() => setGuideOpen(true)} title="How to use FraudShield AI"><CircleHelp size={15}/><span>GUIDE</span></button>
            <button className="icon-button refresh-button" onClick={loadDashboard} disabled={refreshing} title="Refresh dashboard">
              <RefreshCw size={17} className={refreshing ? "spin" : ""} />
            </button>
            <div className="soc-profile-wrap">
              <button className="user-avatar soc-profile-trigger" onClick={() => setProfileOpen((open) => !open)} aria-expanded={profileOpen} aria-label="Open guest demo information">GD</button>
              {profileOpen && <DemoProfilePopover onClose={() => setProfileOpen(false)} onOpenGuide={() => { setProfileOpen(false); setGuideOpen(true); }} />}
            </div>
          </div>
        </header>

        <main className="main-content fs-main-content soc-main-content">
          <div className={`page-heading fs-page-heading soc-page-heading ${page === "overview" ? "soc-overview-heading" : ""}`}>
            <div>
              <span className="heading-kicker">RISK INTELLIGENCE / RETROSPECTIVE SANDBOX</span>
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
            <OverviewPage overview={overview} model={model} shap={globalShap} health={health} graphPreview={graphPreview} topTransactions={topTransactions} navigate={setPage} onOpenInsight={setSelectedInsight} onSelectTransaction={setSelectedTransaction} />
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
          {page === "workbench" && (
            <InvestigationWorkbenchPage
              threshold={
                overview?.test_metrics?.primary_frozen_operating_point?.threshold ??
                model?.threshold_policy?.threshold
              }
            />
          )}
          {page === "graph" && <GraphPage />}
          {page === "global-intelligence" && <GlobalFraudIntelligencePage />}
          {page === "model" && <ModelPage model={model} overview={overview} />}
          {page === "infrastructure" && <InfrastructurePage />}
        </main>

        <footer className="app-footer fs-footer soc-footer">
          <span><Shield size={13} /> FRAUDSHIELD AI</span>
          <span>Retrospective analytics <i /> API-powered intelligence workspace</span>
        </footer>
      </div>

      <TransactionModal
        transaction={selectedTransaction}
        onClose={() => setSelectedTransaction(null)}
      />
      <InsightDialog insight={selectedInsight} onClose={() => setSelectedInsight(null)} />
      {guideOpen && <ProductGuideDialog onClose={() => setGuideOpen(false)} />}
    </div>
  );
}
