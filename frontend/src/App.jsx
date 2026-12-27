import { useEffect, useState } from "react";
import axios from "axios";
import {
  LayoutDashboard, Cpu, Upload, History, Activity,
  AlertTriangle, AlertCircle, RefreshCw, FileImage,
  Search, BarChart3, Download, Eye, CheckCircle, X
} from "lucide-react";
import "./App.css";

const API = "http://127.0.0.1:8000";

const classNames = [
  "IC", "LED", "Capacitor", "Connector",
  "Diode", "Potentiometer", "Resistor", "Transistor"
];

function getStatus(item) {
  return (
    item.status ||
    item.result ||
    item.condition ||
    "Normal"
  ).toString().toUpperCase();
}

function getClass(item) {
  if (item.class_name) return item.class_name;
  if (item.class !== undefined) {
    return typeof item.class === "number"
      ? classNames[item.class] || "Unknown"
      : item.class;
  }
  if (item.class_id !== undefined) {
    return classNames[item.class_id] || "Unknown";
  }
  return "Component";
}

function getStatusClass(status) {
  if (status.includes("DISPLAC")) return "warning";
  if (status.includes("MISSING")) return "danger";
  return "success";
}

function apiUrl(path) {
  if (!path) return "";
  return path.startsWith("http") ? path : `${API}${path}`;
}

function buildGraphEdges(report) {
  const nodes = report
    .map((item, index) => {
      const position = item.reference_position || item.observed_position;
      if (!Array.isArray(position) || position.length < 2) return null;

      const x = Number(position[0]);
      const y = Number(position[1]);
      if (!Number.isFinite(x) || !Number.isFinite(y)) return null;

      return { index, x, y };
    })
    .filter(Boolean);

  const edges = [];
  const seen = new Set();

  nodes.forEach((node) => {
    const nearest = nodes
      .filter((candidate) => candidate.index !== node.index)
      .map((candidate) => ({
        ...candidate,
        distance: Math.hypot(
          candidate.x - node.x,
          candidate.y - node.y
        )
      }))
      .sort((a, b) => a.distance - b.distance)
      .slice(0, 2);

    nearest.forEach((candidate) => {
      const key = [node.index, candidate.index].sort((a, b) => a - b).join("-");
      if (seen.has(key)) return;

      seen.add(key);
      edges.push({
        key,
        x1: node.x * 1000,
        y1: node.y * 700,
        x2: candidate.x * 1000,
        y2: candidate.y * 700
      });
    });
  });

  return { nodes, edges };
}

function ComponentGraph({ report }) {
  const { nodes, edges } = buildGraphEdges(report);

  if (nodes.length === 0) {
    return <p className="chart-empty">No component positions available.</p>;
  }

  return (
    <div className="component-graph">
      <div className="graph-legend">
        <span><i className="normal"></i> Normal</span>
        <span><i className="displaced"></i> Displaced</span>
        <span><i className="missing"></i> Possibly missing</span>
      </div>
      <svg viewBox="0 0 1000 700" role="img"
        aria-label="GNN component relationship graph">
        <g className="graph-edges">
          {edges.map((edge) => (
            <line key={edge.key}
              x1={edge.x1} y1={edge.y1}
              x2={edge.x2} y2={edge.y2} />
          ))}
        </g>
        <g className="graph-nodes">
          {nodes.map((node) => {
            const item = report[node.index];
            const status = getStatus(item);
            const statusType = status.includes("DISPLAC")
              ? "displaced"
              : status.includes("MISSING")
                ? "missing"
                : "normal";

            return (
              <g key={node.index}
                className={`graph-node ${statusType}`}
                transform={`translate(${node.x * 1000} ${node.y * 700})`}>
                <title>{`${getClass(item)} - ${status}`}</title>
                <circle r={statusType === "normal" ? 12 : 15} />
                <text textAnchor="middle" dominantBaseline="central">
                  {item.component ?? node.index + 1}
                </text>
              </g>
            );
          })}
        </g>
      </svg>
      <p className="graph-caption">
        Nodes are component positions; edges connect each component to its two nearest neighbors.
      </p>
    </div>
  );
}

function App() {
  const [reference, setReference] = useState(null);
  const [test, setTest] = useState(null);
  const [referencePreview, setReferencePreview] = useState("");
  const [testPreview, setTestPreview] = useState("");
  const [results, setResults] = useState([]);
  const [history, setHistory] = useState([]);
  const [counts, setCounts] = useState({
    normal: 0, displaced: 0, missing: 0
  });
  const [inspectionImage, setInspectionImage] = useState("");
  const [inspectionVersion, setInspectionVersion] = useState(0);
  const [pipelineMetrics, setPipelineMetrics] = useState(null);
  const [selectedInspection, setSelectedInspection] = useState(null);
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");

  const formatPercent = (value) =>
    `${((Number(value) || 0) * 100).toFixed(1)}%`;

  async function loadHistory() {
    try {
      const response = await axios.get(`${API}/history`);
      setHistory(Array.isArray(response.data) ? response.data : []);
    } catch {
      console.log("History could not be loaded");
    }
  }

  useEffect(() => {
    let cancelled = false;

    axios.get(`${API}/history`)
      .then((response) => {
        if (!cancelled) {
          setHistory(Array.isArray(response.data) ? response.data : []);
        }
      })
      .catch(() => {
        console.log("History could not be loaded");
      });

    return () => {
      cancelled = true;
    };
  }, []);

  const handleReference = (file) => {
    if (!file) return;
    setReference(file);
    setReferencePreview(URL.createObjectURL(file));
  };

  const handleTest = (file) => {
    if (!file) return;
    setTest(file);
    setTestPreview(URL.createObjectURL(file));
  };

  const inspectPCB = async () => {
    if (!reference || !test) {
      setMessage("Please select both PCB images.");
      return;
    }

    setLoading(true);
    setMessage("Uploading images and inspecting PCB...");
    setInspectionImage("");

    try {
      const form = new FormData();
      form.append("reference_image", reference);
      form.append("test_image", test);

      const uploadResponse = await axios.post(`${API}/upload`, form);
      const body = new URLSearchParams();
      body.append("reference_filename", uploadResponse.data.reference_image);
      body.append("test_filename", uploadResponse.data.test_image);

      const response = await axios.post(`${API}/inspect`, body);
      const data = response.data;
      const report = data.inspection_results || data.report || [];

      setResults(Array.isArray(report) ? report : []);
      setCounts({
        normal: data.normal_count ?? 0,
        displaced: data.displaced_count ?? 0,
        missing: data.missing_count ?? 0
      });
      setPipelineMetrics(data.pipeline_metrics || null);

      if (data.inspection_image) {
        setInspectionImage(apiUrl(data.inspection_image));
        setInspectionVersion(Date.now());
      }

      setMessage("PCB inspection completed successfully.");
      loadHistory();
    } catch (error) {
      console.error(error);
      setMessage(
        error.response?.data?.detail ||
        "Inspection failed. Check whether the backend is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const openInspection = (item) => {
    setSelectedInspection(item);
    document.getElementById("inspection-detail")?.scrollIntoView({
      behavior: "smooth"
    });
  };

  const downloadPdf = (item) => {
    const path = item.pdf_report || item.pdf_file;
    if (path) {
      window.open(apiUrl(path), "_blank", "noopener,noreferrer");
    }
  };

  const allReports = history.flatMap((item) =>
    Array.isArray(item.report) ? item.report : []
  );

  const classDistribution = allReports.reduce((distribution, item) => {
    const className = getClass(item);
    distribution[className] = (distribution[className] || 0) + 1;
    return distribution;
  }, {});

  const classChart = Object.entries(classDistribution)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 8);

  const maxClassCount = Math.max(
    1,
    ...classChart.map(([, count]) => count)
  );

  const defectTotals = allReports.reduce(
    (totals, item) => {
      const status = getStatus(item);
      if (status.includes("DISPLAC")) totals.displaced += 1;
      else if (status.includes("MISSING")) totals.missing += 1;
      else totals.normal += 1;
      return totals;
    },
    { normal: 0, displaced: 0, missing: 0 }
  );

  const statusChart = [
    { label: "Normal", value: defectTotals.normal, className: "normal" },
    { label: "Displaced", value: defectTotals.displaced, className: "displaced" },
    { label: "Missing", value: defectTotals.missing, className: "missing" }
  ];
  const statusTotal = statusChart.reduce(
    (total, item) => total + item.value,
    0
  );
  const maxStatusCount = Math.max(
    1,
    ...statusChart.map((item) => item.value)
  );
  const normalPercent = statusTotal
    ? (defectTotals.normal / statusTotal) * 100
    : 0;
  const displacedPercent = statusTotal
    ? (defectTotals.displaced / statusTotal) * 100
    : 0;
  const doughnutBackground = statusTotal
    ? `conic-gradient(#22c55e 0 ${normalPercent}%, #f59e0b ${normalPercent}% ${normalPercent + displacedPercent}%, #ef4444 ${normalPercent + displacedPercent}% 100%)`
    : "#e5e7eb";

  return (
    <div className="app-layout">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><Cpu size={25} /></div>
          <div><h2>PCB-RESCUE</h2><span>Intelligent Inspection</span></div>
        </div>

        <p className="nav-heading">MAIN MENU</p>
        <a className="nav-link active" href="#dashboard">
          <LayoutDashboard size={19} /> Dashboard
        </a>
        <a className="nav-link" href="#inspection">
          <Upload size={19} /> New Inspection
        </a>
        <a className="nav-link" href="#analytics">
          <BarChart3 size={19} /> Analytics
        </a>
        <a className="nav-link" href="#history">
          <History size={19} /> History
        </a>

        <div className="sidebar-bottom">
          <div className="system-status">
            <span className="status-dot"></span> System Ready
            <small>YOLO + GNN inspection platform</small>
          </div>
        </div>
      </aside>

      <main className="main-content" id="dashboard">
        <header className="topbar">
          <div>
            <h1>PCB Inspection Dashboard</h1>
            <p>Monitor, detect and analyze PCB components.</p>
          </div>
          <div className="topbar-right">
            <span className="online">
              <span className="status-dot"></span> System Ready
            </span>
            <div className="user-avatar">PR</div>
          </div>
        </header>

        <section className="welcome-section">
          <div>
            <span className="eyebrow">INTELLIGENT PCB ANALYSIS</span>
            <h2>Welcome to PCB-Rescue</h2>
            <p>Detect displacement, missing components and component patterns.</p>
          </div>
          <Cpu className="welcome-icon" size={75} />
        </section>

        <section className="stats-grid">
          <div className="stat-card">
            <div className="stat-icon blue"><CheckCircle /></div>
            <p>Normal Components</p>
            <h2>{counts.normal}</h2>
            <span>Latest inspection</span>
          </div>
          <div className="stat-card">
            <div className="stat-icon orange"><AlertTriangle /></div>
            <p>Displaced Components</p>
            <h2>{counts.displaced}</h2>
            <span>Latest inspection</span>
          </div>
          <div className="stat-card">
            <div className="stat-icon red"><AlertCircle /></div>
            <p>Possibly Missing</p>
            <h2>{counts.missing}</h2>
            <span>Latest inspection</span>
          </div>
          <div className="stat-card">
            <div className="stat-icon green"><History /></div>
            <p>Total Inspections</p>
            <h2>{history.length}</h2>
            <span>Saved records</span>
          </div>
        </section>

        <section className="analytics-grid" id="analytics">
          <div className="panel">
            <div className="panel-heading">
              <div><h2>Component Distribution</h2><p>Across saved inspection reports</p></div>
              <BarChart3 size={20} />
            </div>
            <div className="bar-chart">
              {classChart.length === 0 ? (
                <p className="chart-empty">Run inspections to populate analytics.</p>
              ) : classChart.map(([name, count]) => (
                <div className="bar-row" key={name}>
                  <span>{name}</span>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{ width: `${(count / maxClassCount) * 100}%` }}
                    />
                  </div>
                  <strong>{count}</strong>
                </div>
              ))}
            </div>
          </div>

          <div className="panel">
            <div className="panel-heading">
              <div><h2>Inspection Status Analytics</h2><p>Normal vs displaced vs missing</p></div>
              <Activity size={20} />
            </div>
            <div className="status-analytics">
              <div className="status-bar-chart">
                {statusChart.map((item) => (
                  <div className="status-bar-row" key={item.label}>
                    <div><span>{item.label}</span><strong>{item.value}</strong></div>
                    <div className="status-bar-track">
                      <div className={`status-bar-fill ${item.className}`}
                        style={{ width: `${(item.value / maxStatusCount) * 100}%` }} />
                    </div>
                  </div>
                ))}
              </div>
              <div className="doughnut-wrap">
                <div className="doughnut-chart"
                  style={{ background: doughnutBackground }}
                  role="img"
                  aria-label="Normal, displaced and missing component doughnut chart">
                  <div><strong>{statusTotal}</strong><span>Total</span></div>
                </div>
                <div className="doughnut-legend">
                  {statusChart.map((item) => (
                    <span key={item.label}>
                      <i className={item.className}></i>
                      {item.label} ({item.value})
                    </span>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </section>

        <section className="panel" id="inspection">
          <div className="panel-heading">
            <div><h2>New PCB Inspection</h2><p>Upload reference and test PCB images.</p></div>
            <span className="panel-tag"><Cpu size={15} /> YOLO + GNN</span>
          </div>

          <div className="upload-grid">
            <div className="upload-box">
              <FileImage size={30} />
              <h3>Reference PCB Image</h3>
              <p>Upload the original PCB image.</p>
              <label className="upload-button">
                <Upload size={16} /> Choose Image
                <input type="file" accept="image/*"
                  onChange={(e) => handleReference(e.target.files[0])} />
              </label>
              {referencePreview && (
                <img className="preview-image" src={referencePreview} alt="Reference PCB" />
              )}
              {reference && <small>{reference.name}</small>}
            </div>

            <div className="upload-box">
              <FileImage size={30} />
              <h3>Test PCB Image</h3>
              <p>Upload the PCB image to inspect.</p>
              <label className="upload-button">
                <Upload size={16} /> Choose Image
                <input type="file" accept="image/*"
                  onChange={(e) => handleTest(e.target.files[0])} />
              </label>
              {testPreview && (
                <img className="preview-image" src={testPreview} alt="Test PCB" />
              )}
              {test && <small>{test.name}</small>}
            </div>
          </div>

          <button className="inspect-button" onClick={inspectPCB} disabled={loading}>
            {loading ? <RefreshCw className="spin" size={18} /> : <Search size={18} />}
            {loading ? "Inspecting PCB..." : "Start PCB Inspection"}
          </button>
          {message && <p className="message">{message}</p>}
        </section>

        {results.length > 0 && (
          <section className="panel" id="component-graph">
            <div className="panel-heading">
              <div>
                <h2>GNN Component Graph</h2>
                <p>Spatial relationships between components in the latest inspection.</p>
              </div>
              <span className="panel-tag"><Cpu size={15} /> Component graph</span>
            </div>
            <ComponentGraph report={results} />
          </section>
        )}

        {inspectionImage && (
          <section className="panel" id="results">
            <div className="panel-heading">
              <div><h2>Annotated Inspection Result</h2><p>Detected components and inspection markings.</p></div>
              <span className="panel-tag">Latest Result</span>
            </div>
            <img className="result-image"
              src={`${inspectionImage}?t=${inspectionVersion}`}
              alt="Annotated PCB inspection result" />
            {pipelineMetrics && (
              <>
                <h3 className="metrics-heading">Evaluation Metrics</h3>
                <div className="pipeline-metrics">
                  <div><span>Accuracy</span><strong>{formatPercent(pipelineMetrics.accuracy)}</strong></div>
                  <div><span>Precision</span><strong>{formatPercent(pipelineMetrics.precision)}</strong></div>
                  <div><span>Recall</span><strong>{formatPercent(pipelineMetrics.recall)}</strong></div>
                  <div><span>F1 score</span><strong>{formatPercent(pipelineMetrics.f1_score)}</strong></div>
                  <div><span>True positives</span><strong>{pipelineMetrics.true_positive ?? 0}</strong></div>
                  <div><span>False positives</span><strong>{pipelineMetrics.false_positive ?? 0}</strong></div>
                  <div><span>False negatives</span><strong>{pipelineMetrics.false_negative ?? 0}</strong></div>
                  <div><span>True negatives</span><strong>{pipelineMetrics.true_negative ?? 0}</strong></div>
                  <div><span>False discovery rate</span><strong>{formatPercent(pipelineMetrics.false_discovery_rate)}</strong></div>
                  <div><span>False-negative rate</span><strong>{formatPercent(pipelineMetrics.false_negative_rate)}</strong></div>
                  <div><span>Match rate</span><strong>{formatPercent(pipelineMetrics.match_rate)}</strong></div>
                  <div><span>Matched</span><strong>{pipelineMetrics.matched_components}/{pipelineMetrics.reference_components}</strong></div>
                  <div><span>Mean displacement</span><strong>{Number(pipelineMetrics.mean_displacement || 0).toFixed(4)}</strong></div>
                  <div><span>GNN mean error</span><strong>{Number(pipelineMetrics.gnn_mean_error || 0).toFixed(4)}</strong></div>
                  <div><span>Verified</span><strong>{pipelineMetrics.verified_components}/{pipelineMetrics.reference_components}</strong></div>
                  <div><span>Manual review</span><strong>{pipelineMetrics.manual_review_components}</strong></div>
                </div>
              </>
            )}
          </section>
        )}

        <section className="panel" id="results-table">
          <div className="panel-heading">
            <div><h2>Component Inspection Details</h2><p>Latest component-level analysis.</p></div>
          </div>
          <div className="table-wrapper">
            <table>
              <thead><tr><th>Component</th><th>Status</th><th>Position</th><th>Displacement</th><th>Verification</th></tr></thead>
              <tbody>
                {results.length === 0 ? (
                  <tr><td colSpan="5" className="empty">Run an inspection to see component details.</td></tr>
                ) : results.map((item, index) => {
                  const status = getStatus(item);
                  return (
                    <tr key={index}>
                      <td>{getClass(item)}</td>
                      <td><span className={`status-pill ${getStatusClass(status)}`}>{status}</span></td>
                      <td>{JSON.stringify(item.position || item.center || item.observed_position || "—")}</td>
                      <td>{item.displacement ?? item.displacement_px ?? "—"}</td>
                      <td>
                        <span className={`status-pill ${item.verification_status === "VERIFIED" ? "success" : "warning"}`}>
                          {item.verification_status || "MANUAL REVIEW"}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        <section className="panel" id="history">
          <div className="panel-heading">
            <div><h2>Inspection History</h2><p>Previously completed PCB inspections.</p></div>
            <button className="refresh-button" onClick={loadHistory}>
              <RefreshCw size={15} /> Refresh
            </button>
          </div>
          <div className="table-wrapper">
            <table>
              <thead><tr><th>Inspection ID</th><th>Date</th><th>Normal</th><th>Displaced</th><th>Missing</th><th>Actions</th></tr></thead>
              <tbody>
                {history.length === 0 ? (
                  <tr><td colSpan="6" className="empty">No inspection history available.</td></tr>
                ) : history.map((item, index) => (
                  <tr key={item.id || index}>
                    <td>#{item.id}</td>
                    <td>{item.inspection_date ? new Date(item.inspection_date).toLocaleString() : "—"}</td>
                    <td>{item.normal_count ?? 0}</td>
                    <td>{item.displaced_count ?? 0}</td>
                    <td>{item.missing_count ?? 0}</td>
                    <td>
                      <div className="action-buttons">
                        <button onClick={() => openInspection(item)} title="View inspection">
                          <Eye size={15} /> View
                        </button>
                        <button onClick={() => downloadPdf(item)} title="Download PDF">
                          <Download size={15} /> PDF
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {selectedInspection && (
          <section className="panel detail-page" id="inspection-detail">
            <div className="panel-heading">
              <div>
                <h2>Inspection #{selectedInspection.id}</h2>
                <p>Individual inspection report and annotated result.</p>
              </div>
              <button className="icon-button" onClick={() => setSelectedInspection(null)}>
                <X size={18} /> Close
              </button>
            </div>

            {selectedInspection.inspection_image && (
              <img className="result-image"
                src={apiUrl(selectedInspection.inspection_image)}
                alt={`Inspection ${selectedInspection.id}`} />
            )}

            {(selectedInspection.report || []).length > 0 && (
              <div className="selected-inspection-graph">
                <h3>GNN Component Graph</h3>
                <ComponentGraph report={selectedInspection.report || []} />
              </div>
            )}

            <div className="detail-summary">
              <div><span>Normal</span><strong>{selectedInspection.normal_count ?? 0}</strong></div>
              <div><span>Displaced</span><strong>{selectedInspection.displaced_count ?? 0}</strong></div>
              <div><span>Missing</span><strong>{selectedInspection.missing_count ?? 0}</strong></div>
            </div>

            <div className="table-wrapper">
              <table>
                <thead><tr><th>Component</th><th>Status</th><th>Displacement</th><th>Verification</th></tr></thead>
                <tbody>
                  {(selectedInspection.report || []).map((item, index) => {
                    const status = getStatus(item);
                    return (
                      <tr key={index}>
                        <td>{getClass(item)}</td>
                        <td><span className={`status-pill ${getStatusClass(status)}`}>{status}</span></td>
                        <td>{item.displacement ?? "—"}</td>
                        <td>
                          <span className={`status-pill ${item.verification_status === "VERIFIED" ? "success" : "warning"}`}>
                            {item.verification_status || "MANUAL REVIEW"}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <button className="download-button" onClick={() => downloadPdf(selectedInspection)}>
              <Download size={16} /> Download PDF Report
            </button>
          </section>
        )}

        <footer>PCB-RESCUE · Intelligent PCB Component Localization</footer>
      </main>
    </div>
  );
}

export default App;
