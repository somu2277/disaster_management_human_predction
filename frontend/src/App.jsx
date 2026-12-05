import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import {
  MapContainer,
  Marker,
  Popup,
  TileLayer,
  useMap,
  useMapEvents,
} from "react-leaflet";
import {
  analyzeImage,
  annotatedImageUrl,
  fetchBriefing,
  fetchHealth,
  fetchResultDetail,
  fetchResults,
} from "./api";
import { MockBadge, MockModeBanner } from "./components/MockIndicators";

const DAMAGE_COLORS = {
  no_damage: "#16a34a",
  minor_damage: "#ca8a04",
  major_damage: "#ea580c",
  destroyed: "#dc2626",
};

function formatFileSize(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(0)} KB`;
  return `${(kb / 1024).toFixed(2)} MB`;
}

function createMarkerIcon(worstClass, survivorCount, isSelected) {
  const fill = DAMAGE_COLORS[worstClass] || "#64748b";
  const ring = isSelected ? "#0369a1" : "#ffffff";
  const badgeHtml =
    survivorCount > 0
      ? `<span class="marker-survivor-badge" title="${survivorCount} survivors">${survivorCount}</span>`
      : "";
  return L.divIcon({
    className: "custom-disaster-marker",
    html: `<div class="marker-pin" style="background:${fill};border-color:${ring};">${badgeHtml}</div>`,
    iconSize: [28, 28],
    iconAnchor: [14, 14],
    popupAnchor: [0, -14],
  });
}

const DRAFT_PIN_ICON = L.divIcon({
  className: "custom-disaster-marker",
  html: `<div class="marker-draft-pin">+</div>`,
  iconSize: [28, 28],
  iconAnchor: [14, 14],
});

function MapRecenter({ center, active }) {
  const map = useMap();
  useEffect(() => {
    if (!active || !Array.isArray(center) || center.length !== 2) return;
    map.setView(center, Math.max(map.getZoom(), 12), { animate: true });
  }, [map, center, active]);
  return null;
}

function MapClickPicker({ enabled, onPick }) {
  useMapEvents({
    click(event) {
      if (!enabled) return;
      onPick(
        Number(event.latlng.lat.toFixed(6)),
        Number(event.latlng.lng.toFixed(6))
      );
    },
  });
  return null;
}

const textCollator = new Intl.Collator(undefined, {
  numeric: true,
  sensitivity: "base",
});

export default function App() {
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [results, setResults] = useState([]);
  const [loadingList, setLoadingList] = useState(true);
  const [listError, setListError] = useState("");

  const [selectedId, setSelectedId] = useState(null);
  const [detail, setDetail] = useState(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  // Optional Situation Briefing state (isolated from predictions)
  const [briefing, setBriefing] = useState(null);
  const [loadingBriefing, setLoadingBriefing] = useState(false);
  const [briefingError, setBriefingError] = useState("");
  const [includeBriefingLoc, setIncludeBriefingLoc] = useState(false);

  // Upload form state
  const fileInputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [previewDims, setPreviewDims] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [manualLat, setManualLat] = useState("");
  const [manualLon, setManualLon] = useState("");
  const [pickOnMap, setPickOnMap] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [liveStatus, setLiveStatus] = useState("");

  // Table sort state
  const [sortCol, setSortCol] = useState("priority");
  const [sortDir, setSortDir] = useState("descending");

  const loadDashboard = useCallback(async () => {
    setLoadingList(true);
    setListError("");
    try {
      const [hData, rData] = await Promise.all([
        fetchHealth().catch((err) => {
          setHealthError(err?.message || "Gateway unreachable");
          return null;
        }),
        fetchResults(100, 0),
      ]);
      if (hData) {
        setHealth(hData);
        setHealthError("");
      }
      const items = rData.items || [];
      setResults(items);
      if (items.length > 0 && !selectedId) {
        setSelectedId(items[0].id);
      }
    } catch (err) {
      setListError(
        err?.response?.data?.detail || err?.message || "Failed to load results"
      );
    } finally {
      setLoadingList(false);
    }
  }, [selectedId]);

  useEffect(() => {
    loadDashboard();
    const timer = setInterval(() => {
      fetchHealth()
        .then((d) => {
          setHealth(d);
          setHealthError("");
        })
        .catch((err) => setHealthError(err?.message || "Gateway unreachable"));
    }, 15000);
    return () => clearInterval(timer);
  }, [loadDashboard]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    let active = true;
    setLoadingDetail(true);
    fetchResultDetail(selectedId)
      .then((data) => {
        if (active) setDetail(data);
      })
      .catch(() => {
        if (active) setDetail(null);
      })
      .finally(() => {
        if (active) setLoadingDetail(false);
      });
    return () => {
      active = false;
    };
  }, [selectedId]);

  useEffect(() => {
    if (!selectedId) {
      setBriefing(null);
      setBriefingError("");
      return;
    }
    let active = true;
    setLoadingBriefing(true);
    setBriefingError("");
    fetchBriefing(selectedId, includeBriefingLoc)
      .then((data) => {
        if (active) setBriefing(data);
      })
      .catch((err) => {
        if (active) {
          setBriefing(null);
          setBriefingError(
            err?.response?.data?.detail ||
              err?.message ||
              "Briefing unavailable right now."
          );
        }
      })
      .finally(() => {
        if (active) setLoadingBriefing(false);
      });
    return () => {
      active = false;
    };
  }, [selectedId, includeBriefingLoc]);

  const sortedResults = useMemo(() => {
    const copy = [...results];
    const factor = sortDir === "ascending" ? 1 : -1;
    copy.sort((a, b) => {
      if (sortCol === "priority") {
        const diff = (a.priority?.score ?? 0) - (b.priority?.score ?? 0);
        if (diff !== 0) return factor * diff;
        return b.created_at.localeCompare(a.created_at);
      }
      if (sortCol === "buildings") {
        return factor * ((a.building_count ?? 0) - (b.building_count ?? 0));
      }
      if (sortCol === "survivors") {
        return factor * ((a.survivor_count ?? 0) - (b.survivor_count ?? 0));
      }
      return factor * textCollator.compare(a.filename || "", b.filename || "");
    });
    return copy;
  }, [results, sortCol, sortDir]);

  const geoResults = useMemo(
    () =>
      sortedResults.filter(
        (r) =>
          r.gps &&
          r.gps.source !== "none" &&
          typeof r.gps.lat === "number" &&
          typeof r.gps.lon === "number"
      ),
    [sortedResults]
  );

  const noLocationResults = useMemo(
    () =>
      sortedResults.filter(
        (r) => !r.gps || r.gps.source === "none" || r.gps.lat === null
      ),
    [sortedResults]
  );

  const mapCenter = useMemo(() => {
    if (
      detail?.gps &&
      typeof detail.gps.lat === "number" &&
      typeof detail.gps.lon === "number"
    ) {
      return [detail.gps.lat, detail.gps.lon];
    }
    if (geoResults.length > 0) {
      return [geoResults[0].gps.lat, geoResults[0].gps.lon];
    }
    return [20.5937, 78.9629];
  }, [detail, geoResults]);

  function handleSort(column, label) {
    const nextDir =
      sortCol === column && sortDir === "descending"
        ? "ascending"
        : "descending";
    setSortCol(column);
    setSortDir(nextDir);
    setLiveStatus(`Sorted by ${label}, ${nextDir}, ${results.length} rows`);
  }

  useEffect(() => {
    if (!file) {
      setPreviewUrl("");
      setPreviewDims(null);
      return undefined;
    }
    const objectUrl = URL.createObjectURL(file);
    setPreviewUrl(objectUrl);
    setPreviewDims(null);
    return () => {
      URL.revokeObjectURL(objectUrl);
    };
  }, [file]);

  function handleFileSelected(chosen) {
    if (!chosen) return;
    setFile(chosen);
    setUploadError("");
  }

  function clearSelectedFile() {
    setFile(null);
    setPreviewDims(null);
    setUploadError("");
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setUploadError("");
    if (!file) {
      setUploadError("Please select or drop a JPEG or PNG drone image first.");
      return;
    }
    const hasLat = manualLat.trim() !== "";
    const hasLon = manualLon.trim() !== "";
    if (hasLat !== hasLon) {
      setUploadError(
        "Provide both latitude and longitude, or leave both blank."
      );
      return;
    }
    if (hasLat && hasLon) {
      const latNum = Number(manualLat);
      const lonNum = Number(manualLon);
      if (
        Number.isNaN(latNum) ||
        Number.isNaN(lonNum) ||
        latNum < -90 ||
        latNum > 90 ||
        lonNum < -180 ||
        lonNum > 180
      ) {
        setUploadError(
          "Coordinates out of range: latitude [-90, 90], longitude [-180, 180]."
        );
        return;
      }
    }

    setSubmitting(true);
    setLiveStatus(`Analyzing ${file.name}...`);
    try {
      const res = await analyzeImage({
        file,
        lat: hasLat ? manualLat.trim() : "",
        lon: hasLon ? manualLon.trim() : "",
      });
      clearSelectedFile();
      setPickOnMap(false);
      await loadDashboard();
      setSelectedId(res.id);
      setDetail(res);
      setLiveStatus(
        `Analysis complete for ${res.filename}: Priority ${res.priority.score} (${res.priority.level}).`
      );
    } catch (err) {
      const msg =
        err?.response?.data?.detail ||
        err?.message ||
        "Upload failed. Check backend service logs.";
      setUploadError(String(msg));
      setLiveStatus("");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to main dashboard
      </a>

      <MockModeBanner health={health} />

      <header className="top-bar">
        <div className="brand-block">
          <div className="brand-mark" aria-hidden="true">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 22s7-5.5 7-12a7 7 0 1 0-14 0c0 6.5 7 12 7 12z" />
              <circle cx="12" cy="10" r="2.5" />
            </svg>
          </div>
          <div>
            <h1>Disaster Response AI</h1>
            <p className="subtitle">
              Aerial Building Damage Severity &amp; Survivor Triage Dashboard
            </p>
          </div>
        </div>

        <nav aria-label="Service health status" className="health-strip">
          <div className={`service-pill ${health ? "ok" : "down"}`}>
            <span className="dot" aria-hidden="true" />
            <span>gateway: {health ? health.status : "unreachable"}</span>
          </div>
          <div
            className={`service-pill ${
              health?.services?.damage_service?.status === "ok" ? "ok" : "down"
            }`}
          >
            <span className="dot" aria-hidden="true" />
            <span>
              damage:{" "}
              {health?.services?.damage_service?.status || "unknown"}
              {health?.services?.damage_service?.mock_mode
                ? " (MOCK)"
                : health?.services?.damage_service?.versions?.building_detector
                  ? ` (${health.services.damage_service.versions.building_detector})`
                  : ""}
            </span>
          </div>
          <div
            className={`service-pill ${
              health?.services?.survivor_service?.status === "ok"
                ? "ok"
                : "down"
            }`}
          >
            <span className="dot" aria-hidden="true" />
            <span>
              survivor:{" "}
              {health?.services?.survivor_service?.status || "unknown"}
              {health?.services?.survivor_service?.mock_mode
                ? " (MOCK)"
                : health?.services?.survivor_service?.versions?.survivor_detector
                  ? ` (${health.services.survivor_service.versions.survivor_detector})`
                  : ""}
            </span>
          </div>
        </nav>
      </header>

      {healthError && (
        <div role="alert" className="error-banner">
          Gateway connectivity error: {healthError}
        </div>
      )}

      <div role="status" aria-live="polite" className="visually-hidden">
        {liveStatus}
      </div>

      <main id="main-content" className="dashboard-grid" tabIndex={-1}>
        {/* Left Sidebar: Upload + Ranked Priority List + No Location List */}
        <aside className="sidebar-column" aria-label="Upload and Triage Queue">
          <section className="panel">
            <h2>Upload Aerial Image</h2>
            <form
              onSubmit={handleSubmit}
              aria-label="Upload disaster aerial imagery"
              noValidate
            >
              <div
                className={`dropzone ${isDragging ? "dragging" : ""} ${
                  file ? "has-file" : ""
                }`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragging(false);
                  if (e.dataTransfer.files?.[0]) {
                    handleFileSelected(e.dataTransfer.files[0]);
                  }
                }}
              >
                <p id="aerial-file-hint" className="visually-hidden">
                  Select or drop a JPEG or PNG drone or satellite image to inspect.
                </p>
                <input
                  id="aerial-file"
                  ref={fileInputRef}
                  name="file"
                  type="file"
                  accept="image/jpeg,image/png"
                  className="visually-hidden"
                  aria-describedby={
                    uploadError
                      ? "aerial-file-hint upload-error-msg"
                      : "aerial-file-hint"
                  }
                  aria-invalid={Boolean(uploadError)}
                  onChange={(e) => handleFileSelected(e.target.files?.[0])}
                />

                {file && previewUrl ? (
                  <div className="preview-card" data-testid="image-preview-card">
                    <div className="preview-thumb-frame">
                      <img
                        src={previewUrl}
                        alt={`Selected aerial preview: ${file.name}`}
                        onLoad={(e) =>
                          setPreviewDims({
                            width: e.currentTarget.naturalWidth,
                            height: e.currentTarget.naturalHeight,
                          })
                        }
                      />
                    </div>
                    <div className="preview-meta-row">
                      <div className="preview-file-info">
                        <span className="preview-filename" title={file.name}>
                          {file.name}
                        </span>
                        <span className="preview-file-sub">
                          {formatFileSize(file.size)}
                          {previewDims
                            ? ` \u00B7 ${previewDims.width} \u00D7 ${previewDims.height} px`
                            : ""}
                        </span>
                      </div>
                      <div className="preview-actions">
                        <label
                          htmlFor="aerial-file"
                          className="secondary-btn compact-btn"
                        >
                          Replace
                        </label>
                        <button
                          type="button"
                          className="ghost-btn compact-btn"
                          onClick={clearSelectedFile}
                        >
                          Clear
                        </button>
                      </div>
                    </div>
                  </div>
                ) : (
                  <label htmlFor="aerial-file" className="dropzone-empty-trigger">
                    <span className="dropzone-icon" aria-hidden="true">
                      <svg
                        width="22"
                        height="22"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      >
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                        <polyline points="17 8 12 3 7 8" />
                        <line x1="12" y1="3" x2="12" y2="15" />
                      </svg>
                    </span>
                    <span className="dropzone-title">
                      Drop aerial JPEG or PNG here
                    </span>
                    <span className="dropzone-sub">
                      Supports drone &amp; satellite disaster imagery
                    </span>
                    <span className="dropzone-browse-pill">Browse Image</span>
                  </label>
                )}
              </div>

              <div className="coord-grid">
                <div className="field">
                  <label htmlFor="manual-lat">Latitude (optional)</label>
                  <input
                    id="manual-lat"
                    name="lat"
                    type="text"
                    inputMode="decimal"
                    placeholder="e.g. 15.8281"
                    value={manualLat}
                    onChange={(e) => setManualLat(e.target.value)}
                    aria-describedby="gps-help"
                  />
                </div>
                <div className="field">
                  <label htmlFor="manual-lon">Longitude (optional)</label>
                  <input
                    id="manual-lon"
                    name="lon"
                    type="text"
                    inputMode="decimal"
                    placeholder="e.g. 78.0373"
                    value={manualLon}
                    onChange={(e) => setManualLon(e.target.value)}
                    aria-describedby="gps-help"
                  />
                </div>
              </div>
              <p id="gps-help" className="hint-text">
                EXIF GPS is read automatically. If missing, enter coordinates or
                pick on the map.
              </p>

              <div className="form-actions">
                <button
                  type="button"
                  className={`secondary-btn ${pickOnMap ? "active" : ""}`}
                  aria-pressed={pickOnMap}
                  onClick={() => setPickOnMap((v) => !v)}
                >
                  {pickOnMap ? "Click Map Now..." : "Place Pin on Map"}
                </button>
                <button
                  type="submit"
                  className="primary-btn"
                  disabled={submitting}
                >
                  {submitting ? "Analyzing..." : "Analyze Scene"}
                </button>
              </div>

              {uploadError && (
                <p id="upload-error-msg" role="alert" className="inline-error">
                  {uploadError}
                </p>
              )}
            </form>
          </section>

          <section className="panel">
            <div className="panel-header-row">
              <h2 id="priority-table-heading">
                Priority Triage Queue ({results.length})
              </h2>
              <button
                type="button"
                className="ghost-btn"
                onClick={loadDashboard}
              >
                Refresh
              </button>
            </div>

            {loadingList ? (
              <p className="muted-state">Loading results...</p>
            ) : listError ? (
              <p role="alert" className="inline-error">
                {listError}
              </p>
            ) : results.length === 0 ? (
              <p className="muted-state">
                No scenes analyzed yet. Upload an aerial image above to begin.
              </p>
            ) : (
              <div
                className="table-scroll"
                role="region"
                aria-labelledby="priority-table-heading"
                tabIndex={0}
              >
                <table className="triage-table">
                  <caption className="visually-hidden">
                    Analyzed disaster scenes ranked by priority
                  </caption>
                  <thead>
                    <tr>
                      <th
                        scope="col"
                        aria-sort={sortCol === "filename" ? sortDir : undefined}
                      >
                        <button
                          type="button"
                          aria-description="Sortable"
                          onClick={() => handleSort("filename", "Scene")}
                        >
                          Scene
                        </button>
                      </th>
                      <th
                        scope="col"
                        aria-sort={sortCol === "priority" ? sortDir : undefined}
                      >
                        <button
                          type="button"
                          aria-description="Sortable"
                          onClick={() => handleSort("priority", "Priority")}
                        >
                          Priority
                        </button>
                      </th>
                      <th
                        scope="col"
                        aria-sort={
                          sortCol === "buildings" ? sortDir : undefined
                        }
                      >
                        <button
                          type="button"
                          aria-description="Sortable"
                          onClick={() => handleSort("buildings", "Buildings")}
                        >
                          Bldgs
                        </button>
                      </th>
                      <th
                        scope="col"
                        aria-sort={
                          sortCol === "survivors" ? sortDir : undefined
                        }
                      >
                        <button
                          type="button"
                          aria-description="Sortable"
                          onClick={() => handleSort("survivors", "Survivors")}
                        >
                          Surv
                        </button>
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {sortedResults.map((row) => {
                      const active = row.id === selectedId;
                      return (
                        <tr
                          key={row.id}
                          className={active ? "selected-row" : ""}
                        >
                          <td>
                            <div className="scene-cell">
                              <button
                                type="button"
                                className="row-select-btn"
                                onClick={() => setSelectedId(row.id)}
                              >
                                {row.filename}
                              </button>
                              <MockBadge mockMode={row.mock_mode} />
                            </div>
                          </td>
                          <td>
                            <span
                              className="priority-chip"
                              data-level={row.priority?.level || "LOW"}
                            >
                              {row.priority?.score} {row.priority?.level}
                            </span>
                          </td>
                          <td>{row.building_count}</td>
                          <td>
                            {row.survivor_count > 0 ? (
                              <span className="survivor-chip">
                                {row.survivor_count}
                              </span>
                            ) : (
                              0
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section className="panel">
            <h2>No Location ({noLocationResults.length})</h2>
            {noLocationResults.length === 0 ? (
              <p className="muted-state">
                All analyzed scenes have GPS coordinates.
              </p>
            ) : (
              <ul className="no-gps-list">
                {noLocationResults.map((item) => (
                  <li key={item.id}>
                    <button
                      type="button"
                      className={`no-gps-btn ${
                        item.id === selectedId ? "selected" : ""
                      }`}
                      onClick={() => setSelectedId(item.id)}
                    >
                      <span className="scene-cell">
                        <span>{item.filename}</span>
                        <MockBadge mockMode={item.mock_mode} />
                      </span>
                      <span>
                        Score {item.priority?.score} ({item.priority?.level})
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </aside>

        {/* Right Area: Map + Selected Scene Detail Panel */}
        <section className="workspace-column" aria-label="Map and Scene Details">
          <div className="panel map-panel">
            <div className="panel-header-row">
              <h2>Incident Map ({geoResults.length} geolocated)</h2>
              <div className="legend-row" aria-label="Map marker legend">
                <span className="legend-item">
                  <i style={{ background: DAMAGE_COLORS.no_damage }} /> No
                  damage
                </span>
                <span className="legend-item">
                  <i style={{ background: DAMAGE_COLORS.minor_damage }} /> Minor
                </span>
                <span className="legend-item">
                  <i style={{ background: DAMAGE_COLORS.major_damage }} /> Major
                </span>
                <span className="legend-item">
                  <i style={{ background: DAMAGE_COLORS.destroyed }} />{" "}
                  Destroyed
                </span>
                <span className="legend-item">
                  <i className="purple-dot" /> Survivor badge
                </span>
              </div>
            </div>

            <div className={`map-wrapper ${pickOnMap ? "picking-cursor" : ""}`}>
              <MapContainer
                center={mapCenter}
                zoom={geoResults.length > 0 ? 12 : 4}
                className="leaflet-box"
              >
                <TileLayer
                  attribution="&copy; OpenStreetMap contributors"
                  url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
                />
                <MapRecenter
                  center={mapCenter}
                  active={
                    !pickOnMap &&
                    Boolean(detail?.gps?.lat != null || geoResults.length > 0)
                  }
                />
                <MapClickPicker
                  enabled={pickOnMap}
                  onPick={(lat, lon) => {
                    setManualLat(String(lat));
                    setManualLon(String(lon));
                    setPickOnMap(false);
                    setLiveStatus(`Pinned coordinates ${lat}, ${lon}`);
                  }}
                />

                {manualLat !== "" &&
                  manualLon !== "" &&
                  !Number.isNaN(Number(manualLat)) &&
                  !Number.isNaN(Number(manualLon)) && (
                    <Marker
                      position={[Number(manualLat), Number(manualLon)]}
                      icon={DRAFT_PIN_ICON}
                    >
                      <Popup>Pending upload location</Popup>
                    </Marker>
                  )}

                {geoResults.map((item) => (
                  <Marker
                    key={item.id}
                    position={[item.gps.lat, item.gps.lon]}
                    icon={createMarkerIcon(
                      item.worst_class,
                      item.survivor_count,
                      item.id === selectedId
                    )}
                    eventHandlers={{
                      click: () => setSelectedId(item.id),
                    }}
                  >
                    <Popup>
                      <strong>{item.filename}</strong>
                      <br />
                      Priority: {item.priority?.score} ({item.priority?.level})
                      <br />
                      Buildings: {item.building_count} | Survivors:{" "}
                      {item.survivor_count}
                    </Popup>
                  </Marker>
                ))}
              </MapContainer>
            </div>
          </div>

          <section className="panel detail-panel" aria-label="Selected Scene Analysis">
            <h2>Scene Inspection</h2>
            {loadingDetail ? (
              <p className="muted-state">Loading scene details...</p>
            ) : !detail ? (
              <p className="muted-state">
                Select a scene from the triage table or map to inspect
                detections and annotated imagery.
              </p>
            ) : (
              <div className="detail-grid">
                <div className="annotated-frame">
                  <img
                    src={annotatedImageUrl(detail.id)}
                    alt={`Annotated aerial prediction for ${detail.filename}`}
                  />
                </div>

                <div className="detail-meta">
                  <div className="detail-headline">
                    <div className="scene-cell">
                      <h3>{detail.filename}</h3>
                      <MockBadge mockMode={detail.mock_mode} />
                    </div>
                    <span
                      className="priority-chip"
                      data-level={detail.priority?.level || "LOW"}
                    >
                      {detail.priority?.score}/10 {detail.priority?.level}
                    </span>
                  </div>
                  <p className="explanation-text">
                    {detail.priority?.explanation}
                  </p>

                  <dl className="meta-dl">
                    <div>
                      <dt>GPS Source</dt>
                      <dd>
                        <code>{detail.gps?.source}</code>
                        {detail.gps?.lat !== null &&
                        detail.gps?.lat !== undefined
                          ? ` (${detail.gps.lat}, ${detail.gps.lon})`
                          : " (No coordinates)"}
                      </dd>
                    </div>
                    <div>
                      <dt>Latency</dt>
                      <dd>
                        {detail.timings_ms?.total} ms total (damage{" "}
                        {detail.timings_ms?.damage ?? "-"} ms, survivors{" "}
                        {detail.timings_ms?.survivors ?? "-"} ms)
                      </dd>
                    </div>
                    {detail.model_versions &&
                      Object.keys(detail.model_versions).length > 0 && (
                        <div>
                          <dt>Models</dt>
                          <dd>
                            {Object.entries(detail.model_versions)
                              .map(([k, v]) => `${k}: ${v}`)
                              .join(" | ")}
                          </dd>
                        </div>
                      )}
                  </dl>

                  {detail.damage?.status === "unavailable" ? (
                    <div role="alert" className="inline-error">
                      Damage service unavailable: {detail.damage.error}
                    </div>
                  ) : (
                    <div className="counts-grid">
                      <div className="count-card green">
                        <span>No damage</span>
                        <strong>{detail.damage?.counts?.no_damage ?? 0}</strong>
                      </div>
                      <div className="count-card yellow">
                        <span>Minor</span>
                        <strong>
                          {detail.damage?.counts?.minor_damage ?? 0}
                        </strong>
                      </div>
                      <div className="count-card orange">
                        <span>Major</span>
                        <strong>
                          {detail.damage?.counts?.major_damage ?? 0}
                        </strong>
                      </div>
                      <div className="count-card red">
                        <span>Destroyed</span>
                        <strong>{detail.damage?.counts?.destroyed ?? 0}</strong>
                      </div>
                    </div>
                  )}

                  {detail.survivors?.status === "unavailable" ? (
                    <div role="alert" className="inline-error">
                      Survivor service unavailable: {detail.survivors.error}
                    </div>
                  ) : (
                    <div className="detections-summary">
                      <h4>
                        Detected Survivors ({detail.survivors?.count ?? 0})
                      </h4>
                      {detail.survivors?.detections?.length > 0 ? (
                        <ul className="conf-list">
                          {detail.survivors.detections.slice(0, 12).map((d, i) => (
                            <li key={i}>
                              Person #{i + 1}: confidence{" "}
                              <strong>{(d.confidence * 100).toFixed(1)}%</strong>
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <p className="muted-state">No survivors detected.</p>
                      )}
                    </div>
                  )}

                  {detail.damage?.buildings?.length > 0 && (
                    <div className="detections-summary">
                      <h4>
                        Building Predictions (showing top{" "}
                        {Math.min(8, detail.damage.buildings.length)} of{" "}
                        {detail.damage.buildings.length})
                      </h4>
                      <ul className="conf-list">
                        {detail.damage.buildings.slice(0, 8).map((b, i) => {
                          const clsProb = b.class_probs?.[b.damage_class] ?? 0;
                          return (
                            <li key={i}>
                              #{i + 1} <strong>{b.damage_class}</strong> (cls{" "}
                              {(clsProb * 100).toFixed(1)}%, det{" "}
                              {(b.detector_confidence * 100).toFixed(1)}%)
                            </li>
                          );
                        })}
                      </ul>
                    </div>
                  )}
                </div>
              </div>
            )}

            {detail && (
              <section
                className="briefing-card"
                aria-label="Situation Briefing"
              >
                <div className="briefing-header">
                  <div className="briefing-title-group">
                    <h3>Situation Briefing</h3>
                    {briefing && (
                      <span
                        className={`briefing-badge ${
                          briefing.source === "groq" ? "groq" : "template"
                        }`}
                      >
                        {briefing.source === "groq"
                          ? "AI-written summary (Groq)"
                          : "Auto-generated summary (template)"}
                      </span>
                    )}
                    <span
                      className="briefing-tooltip"
                      tabIndex={0}
                      title="Written automatically from the detection results. Not a model prediction."
                      aria-label="Written automatically from the detection results. Not a model prediction."
                    >
                      ?
                    </span>
                  </div>
                  <div className="briefing-toggle">
                    <input
                      id="briefing-include-loc"
                      type="checkbox"
                      checked={includeBriefingLoc}
                      onChange={(e) => setIncludeBriefingLoc(e.target.checked)}
                    />
                    <label htmlFor="briefing-include-loc">
                      Include approximate location in AI briefing
                    </label>
                  </div>
                </div>
                <p className="briefing-disclaimer">
                  Written automatically from the detection results. Not a model
                  prediction.
                </p>
                {loadingBriefing ? (
                  <div
                    className="briefing-skeleton"
                    aria-label="Loading situation briefing"
                  >
                    <div className="skeleton-line" />
                    <div className="skeleton-line short" />
                  </div>
                ) : briefingError ? (
                  <p className="muted-state">
                    Briefing unavailable: {briefingError}
                  </p>
                ) : briefing ? (
                  <p className="briefing-text">{briefing.text}</p>
                ) : null}
              </section>
            )}
          </section>
        </section>
      </main>
    </div>
  );
}
