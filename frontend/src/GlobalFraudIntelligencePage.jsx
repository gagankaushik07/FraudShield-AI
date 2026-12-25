import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";
import ReactECharts from "echarts-for-react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Clock3,
  Database,
  ExternalLink,
  Globe,
  Info,
  MapPin,
  RefreshCw,
  Server,
  ShieldCheck,
  Wifi,
} from "lucide-react";
import "./global-intelligence.css";

const MAP_DATA_URL = "/data/world-countries-110m.geojson";
const SOURCE_URL = "https://data.unodc.org/datareport/other-crime";

const IC3_2025_COMPLAINANTS = [
  ["Canada", "CAN", 7479], ["India", "IND", 5879], ["Japan", "JPN", 5764],
  ["United Kingdom", "GBR", 4106], ["Germany", "DEU", 3056], ["Philippines", "PHL", 2725],
  ["Brazil", "BRA", 2686], ["France", "FRA", 2326], ["Colombia", "COL", 2222],
  ["Australia", "AUS", 2069], ["Mexico", "MEX", 1654], ["South Africa", "ZAF", 1532],
  ["Pakistan", "PAK", 1514], ["Nigeria", "NGA", 1219], ["Greece", "GRC", 1205],
  ["Iran", "IRN", 1101], ["China", "CHN", 1030], ["Spain", "ESP", 993],
  ["Türkiye", "TUR", 944], ["Italy", "ITA", 918],
];

const IC3_2025_WIRE_DESTINATIONS = [
  ["Hong Kong", "HKG", 1858], ["Mexico", "MEX", 1782], ["Indonesia", "IDN", 1685],
  ["Vietnam", "VNM", 1583], ["Philippines", "PHL", 1538], ["China", "CHN", 1301],
  ["India", "IND", 918], ["Costa Rica", "CRI", 831],
  ["United Kingdom", "GBR", 767], ["United Arab Emirates", "ARE", 550],
];

const ECB_PAY_URL = "https://data.ecb.europa.eu/data/datasets/PAY";
const INTERPOL_2026_URL = "https://www.interpol.int/News-and-Events/News/2026/INTERPOL-report-warns-of-increasingly-sophisticated-global-financial-fraud-threat";
const INTERPOL_2026_PDF_URL = "https://www.interpol.int/content/download/24291/file/INTERPOL%2BGlobal%2BFinancial%2BFraud%2BThreat%2BAssessment%2B2026.pdf";
const GLOBE_TEXTURE_URL = "https://cdn.jsdelivr.net/npm/three-globe@2.45.7/example/img/earth-night.jpg";
const SKY_TEXTURE_URL = "https://cdn.jsdelivr.net/npm/three-globe@2.45.7/example/img/night-sky.png";

function formatNumber(value, digits = 1) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return "Not reported";
  return parsed.toLocaleString("en-IN", { maximumFractionDigits: digits });
}

function observationValue(item) {
  if (!item) return "Not reported";
  if (item.value !== null && item.value !== undefined) return formatNumber(item.value, 2);
  if (item.value_str) return item.value_str + " (suppressed)";
  return "Not reported";
}

function escapeTooltip(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character]);
}

function getCountryCenter(feature) {
  const geometry = feature?.geometry;
  if (!geometry?.coordinates) return null;
  const polygons = geometry.type === "Polygon"
    ? [geometry.coordinates]
    : geometry.type === "MultiPolygon"
      ? geometry.coordinates
      : [];
  const rings = polygons.map((polygon) => polygon?.[0] || []).filter((ring) => ring.length);
  if (!rings.length) return null;
  const ring = rings.reduce((best, candidate) => candidate.length > best.length ? candidate : best);
  const referenceLongitude = Number(ring[0][0]);
  let longitudeTotal = 0;
  let latitudeTotal = 0;
  let count = 0;
  for (const point of ring) {
    if (!Array.isArray(point) || point.length < 2) continue;
    let longitude = Number(point[0]);
    const latitude = Number(point[1]);
    if (!Number.isFinite(longitude) || !Number.isFinite(latitude)) continue;
    while (longitude - referenceLongitude > 180) longitude -= 360;
    while (longitude - referenceLongitude < -180) longitude += 360;
    longitudeTotal += longitude;
    latitudeTotal += latitude;
    count += 1;
  }
  if (!count) return null;
  let longitude = longitudeTotal / count;
  if (longitude > 180) longitude -= 360;
  if (longitude < -180) longitude += 360;
  return { lat: latitudeTotal / count, lng: longitude };
}

function buildCountryColor(value, maxValue) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return "rgba(29, 43, 70, 0.58)";
  }
  const ratio = maxValue > 0
    ? Math.log1p(Math.max(0, Number(value))) / Math.log1p(maxValue)
    : 0;
  if (ratio < 0.34) return "rgba(35, 88, 159, 0.82)";
  if (ratio < 0.68) return "rgba(35, 151, 211, 0.86)";
  if (ratio < 0.88) return "rgba(47, 201, 235, 0.88)";
  return "rgba(151, 125, 255, 0.9)";
}

export default function GlobalFraudIntelligencePage() {
  const mountRef = useRef(null);
  const globeRef = useRef(null);
  const mapStatsRef = useRef({});
  const selectedIsoRef = useRef("IND");
  const [countryFeatures, setCountryFeatures] = useState([]);
  const [coverage, setCoverage] = useState(null);
  const [mapData, setMapData] = useState(null);
  const [ecbData, setEcbData] = useState(null);
  const [selectedIso, setSelectedIso] = useState("IND");
  const [countryProfile, setCountryProfile] = useState(null);
  const [dataLayer, setDataLayer] = useState("unodc_fraud");
  const indicator = dataLayer === "unodc_cyber_fraud" ? "cyber_fraud" : "fraud";
  const [unit, setUnit] = useState("rate");
  const [year, setYear] = useState("latest");
  const [loadingMap, setLoadingMap] = useState(true);
  const [loadingProfile, setLoadingProfile] = useState(false);
  const [sourceError, setSourceError] = useState("");
  const [mapError, setMapError] = useState("");
  const [globeStatus, setGlobeStatus] = useState("loading");
  const [hoveredCountry, setHoveredCountry] = useState(null);
  const [sourceTimestamp, setSourceTimestamp] = useState(null);
  const [infrastructure, setInfrastructure] = useState({
    loading: true,
    status: "checking",
    roundTripMs: null,
    checkedAt: null,
    health: null,
    error: "",
  });

  const countryOptions = useMemo(() => (
    [...countryFeatures]
      .map((feature) => ({
        iso3: feature?.properties?.iso_a3,
        name: feature?.properties?.name,
      }))
      .filter((item) => /^[A-Z]{3}$/.test(item.iso3 || "") && item.name)
      .sort((a, b) => a.name.localeCompare(b.name))
  ), [countryFeatures]);

  const isUnodcLayer = dataLayer.startsWith("unodc_");
  const isEcbLayer = dataLayer === "ecb_payment_fraud";
  const activeMapCountries = useMemo(() => {
    if (isUnodcLayer) return mapData?.countries || [];
    if (isEcbLayer) return ecbData?.countries || [];
    const rows = dataLayer === "ic3_complainants_2025"
      ? IC3_2025_COMPLAINANTS
      : IC3_2025_WIRE_DESTINATIONS;
    const unitLabel = dataLayer === "ic3_complainants_2025"
      ? "IC3 foreign complainants · 2025"
      : "IC3 reported wire destinations · 2025";
    return rows.map(([country, iso3, value]) => ({
      country, iso3, value, value_str: null, status: "reported", year: 2025, unit: unitLabel,
    }));
  }, [dataLayer, isUnodcLayer, isEcbLayer, mapData, ecbData]);

  const mapStats = useMemo(() => {
    const result = {};
    for (const item of activeMapCountries) result[item.iso3] = item;
    return result;
  }, [activeMapCountries]);

  const rankedCountries = useMemo(() => (
    [...activeMapCountries].sort((a, b) => {
      const aValue = a.value === null || a.value === undefined ? -Infinity : Number(a.value);
      const bValue = b.value === null || b.value === undefined ? -Infinity : Number(b.value);
      return bValue - aValue || String(a.country || "").localeCompare(String(b.country || ""));
    })
  ), [activeMapCountries]);

  const reportedValues = useMemo(() => (
    activeMapCountries
      .map((item) => Number(item.value))
      .filter((value) => Number.isFinite(value) && value >= 0)
  ), [activeMapCountries]);

  const maxMapValue = useMemo(
    () => (reportedValues.length ? Math.max(...reportedValues) : 0),
    [reportedValues]
  );

  const selectedFeature = countryFeatures.find(
    (feature) => feature?.properties?.iso_a3 === selectedIso
  );
  const selectedCountryName = countryProfile?.country
    || selectedFeature?.properties?.name
    || countryOptions.find((item) => item.iso3 === selectedIso)?.name
    || selectedIso;

  const checkInfrastructure = useCallback(async () => {
    setInfrastructure((current) => ({ ...current, loading: true, error: "" }));
    const startedAt = performance.now();
    try {
      const response = await axios.get("/api/health", { timeout: 60000, headers: { Accept: "application/json" } });
      const roundTripMs = performance.now() - startedAt;
      setInfrastructure({
        loading: false,
        status: response.data?.status === "healthy" ? "healthy" : "degraded",
        roundTripMs,
        checkedAt: new Date().toISOString(),
        health: response.data,
        error: "",
      });
    } catch (error) {
      setInfrastructure((current) => ({
        ...current,
        loading: false,
        status: "unreachable",
        roundTripMs: null,
        checkedAt: new Date().toISOString(),
        error: error.response?.data?.detail || error.message || "API health check failed.",
      }));
    }
  }, []);

  useEffect(() => { checkInfrastructure(); }, [checkInfrastructure]);

  const loadMapData = useCallback(async (signal) => {
    setLoadingMap(true);
    setSourceError("");
    if (isEcbLayer) {
      try {
        const response = await axios.get("/api/v1/intelligence/ecb/payment-fraud", { timeout: 45000, signal });
        setEcbData(response.data);
        setMapData(null);
        setSourceTimestamp(response.data.retrieved_at || null);
        setSourceError("");
      } catch (error) {
        if (!axios.isCancel(error) && error.name !== "CanceledError") {
          setEcbData(null);
          setSourceError(error.response?.data?.detail || "The ECB PAY public data source is temporarily unavailable.");
        }
      } finally {
        if (!signal?.aborted) setLoadingMap(false);
      }
      return;
    }
    if (!isUnodcLayer) {
      setMapData(null);
      setEcbData(null);
      setSourceTimestamp(null);
      setLoadingMap(false);
      return;
    }
    setEcbData(null);
    try {
      const response = await axios.get("/api/v1/intelligence/countries", {
        params: { indicator, unit, year },
        timeout: 45000,
        signal,
      });
      setMapData(response.data);
      setSourceTimestamp(response.data.retrieved_at || null);
    } catch (error) {
      if (axios.isCancel(error) || error.name === "CanceledError") return;
      const detail = error.response?.data?.detail;
      setSourceError(detail || "The UNODC public data source is temporarily unavailable.");
      setMapData(null);
    } finally {
      if (!signal?.aborted) setLoadingMap(false);
    }
  }, [indicator, unit, year, isUnodcLayer, isEcbLayer]);

  useEffect(() => {
    let active = true;
    fetch(MAP_DATA_URL, { cache: "force-cache" })
      .then((response) => {
        if (!response.ok) throw new Error("Country boundary data could not be loaded.");
        return response.json();
      })
      .then((geojson) => {
        if (active) setCountryFeatures(Array.isArray(geojson.features) ? geojson.features : []);
      })
      .catch((error) => {
        if (active) setMapError(error.message || "Unable to load world country boundaries.");
      });

    axios.get("/api/v1/intelligence/coverage", { timeout: 45000 })
      .then((response) => {
        if (active) setCoverage(response.data);
      })
      .catch(() => {
        if (active) setCoverage(null);
      });

    return () => { active = false; };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    loadMapData(controller.signal);
    return () => controller.abort();
  }, [loadMapData]);

  useEffect(() => {
    selectedIsoRef.current = selectedIso;
    setLoadingProfile(true);
    setCountryProfile(null);
    const controller = new AbortController();

    axios.get("/api/v1/intelligence/countries/" + encodeURIComponent(selectedIso), {
      timeout: 45000,
      signal: controller.signal,
    })
      .then((response) => setCountryProfile(response.data))
      .catch((error) => {
        if (!axios.isCancel(error) && error.name !== "CanceledError") {
          setCountryProfile({
            available: false,
            message: error.response?.data?.detail || "Country detail data is temporarily unavailable.",
          });
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingProfile(false);
      });

    return () => controller.abort();
  }, [selectedIso]);

  useEffect(() => {
    mapStatsRef.current = mapStats;
    const globe = globeRef.current;
    if (!globe || !countryFeatures.length) return;
    globe
      .polygonCapColor((feature) => {
        const stat = mapStatsRef.current[feature?.properties?.iso_a3];
        return buildCountryColor(stat?.value, maxMapValue);
      })
      .polygonAltitude((feature) => (
        feature?.properties?.iso_a3 === selectedIsoRef.current ? 0.018 : 0.0015
      ));
  }, [mapStats, maxMapValue, countryFeatures.length, selectedIso]);

  useEffect(() => {
    if (!countryFeatures.length || !mountRef.current) return undefined;
    let globe;
    let resizeObserver;
    let script;
    let active = true;
    const container = mountRef.current;

    const createGlobe = () => {
      if (!active) return;
      if (typeof window.Globe !== "function") {
        setGlobeStatus("unavailable");
        return;
      }
      try {
        globe = new window.Globe(container)
        .backgroundColor("#050817")
        .globeImageUrl(GLOBE_TEXTURE_URL)
        .bumpImageUrl("https://cdn.jsdelivr.net/npm/three-globe@2.45.7/example/img/earth-topology.png")
        .backgroundImageUrl(SKY_TEXTURE_URL)
        .showAtmosphere(true)
        .atmosphereColor("#438fff")
        .atmosphereAltitude(0.19)
        .showGraticules(true)
        .polygonsData(countryFeatures)
        .polygonGeoJsonGeometry((feature) => feature.geometry)
        .polygonCapColor((feature) => {
          const stat = mapStatsRef.current[feature?.properties?.iso_a3];
          return buildCountryColor(stat?.value, maxMapValue);
        })
        .polygonSideColor(() => "rgba(17, 35, 68, 0.56)")
        .polygonStrokeColor(() => "rgba(95, 176, 255, 0.62)")
        .polygonAltitude((feature) => (
          feature?.properties?.iso_a3 === selectedIsoRef.current ? 0.018 : 0.0015
        ))
        .polygonCapCurvatureResolution(1.5)
        .polygonsTransitionDuration(450)
        .polygonLabel((feature) => {
          const iso3 = feature?.properties?.iso_a3;
          const stat = mapStatsRef.current[iso3];
          const label = stat
            ? stat.value !== null && stat.value !== undefined
              ? formatNumber(stat.value, 2) + " " + (stat.unit || "")
              : stat.value_str || "Not reported / suppressed"
            : isUnodcLayer
              ? "No UNODC observation in this selection"
              : isEcbLayer
                ? "No ECB PAY observation for this reference area"
                : "Not included in this published IC3 top-country table";
          const yearLabel = stat?.year ? " · " + stat.year : "";
          return '<div class="gfi-globe-tooltip"><strong>' +
            escapeTooltip(feature?.properties?.name || "Country") +
            '</strong><span>' + escapeTooltip(iso3 || "—") +
            '</span><em>' + escapeTooltip(label + yearLabel) + "</em></div>";
        })
        .onPolygonHover((feature) => {
          const iso3 = feature?.properties?.iso_a3;
          setHoveredCountry(iso3 ? {
            iso3,
            name: feature?.properties?.name || iso3,
          } : null);
        })
        .onPolygonClick((feature, event, coordinates) => {
          const iso3 = feature?.properties?.iso_a3;
          if (!/^[A-Z]{3}$/.test(iso3 || "")) return;
          setSelectedIso(iso3);
          if (coordinates) {
            globe.pointOfView({
              lat: coordinates.lat,
              lng: coordinates.lng,
              altitude: 1.85,
            }, 900);
          }
        })
        .pointsData([{
          lat: 1.3521,
          lng: 103.8198,
          name: "Render web service",
          label: "Actual application hosting region · Singapore",
        }])
        .pointLat("lat")
        .pointLng("lng")
        .pointColor(() => "#b8a5ff")
        .pointAltitude(0.025)
        .pointRadius(0.17)
        .pointResolution(12)
        .pointLabel((point) => (
          '<div class="gfi-globe-tooltip"><strong>' +
          escapeTooltip(point.name) + '</strong><em>' +
          escapeTooltip(point.label) + "</em></div>"
        ))
        .width(container.clientWidth || 720)
        .height(container.clientHeight || 540)
        .onGlobeReady(() => setGlobeStatus("ready"));

      const controls = globe.controls();
      controls.autoRotate = true;
      controls.autoRotateSpeed = 0.34;
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.minDistance = 145;
      controls.maxDistance = 520;

      globe.pointOfView({ lat: 18, lng: 8, altitude: 2.35 }, 0);
      globeRef.current = globe;

      if (typeof ResizeObserver !== "undefined") {
        resizeObserver = new ResizeObserver(() => {
          if (!globe || !container.clientWidth) return;
          globe.width(container.clientWidth).height(container.clientHeight || 540);
        });
        resizeObserver.observe(container);
      } else {
        const handleResize = () => {
          if (globe && container.clientWidth) {
            globe.width(container.clientWidth).height(container.clientHeight || 540);
          }
        };
        window.addEventListener("resize", handleResize);
        resizeObserver = { disconnect: () => window.removeEventListener("resize", handleResize) };
      }
      setGlobeStatus("loading");
      } catch (error) {
        setGlobeStatus("unavailable");
        setMapError(error.message || "The 3D globe could not be initialized.");
      }
    };

    if (typeof window.Globe === "function") {
      createGlobe();
    } else {
      script = document.createElement("script");
      script.src = "https://cdn.jsdelivr.net/npm/globe.gl@2.46.2/dist/globe.gl.min.js";
      script.async = true;
      script.onload = createGlobe;
      script.onerror = () => {
        if (active) {
          setGlobeStatus("unavailable");
          setMapError("The 3D globe renderer could not be downloaded from its CDN.");
        }
      };
      document.head.appendChild(script);
    }

    return () => {
      active = false;
      if (script) {
        script.onload = null;
        script.onerror = null;
      }
      resizeObserver?.disconnect();
      if (globe) {
        globe.pauseAnimation();
        globeRef.current = null;
      }
      if (container) container.innerHTML = "";
    };
  }, [countryFeatures, isUnodcLayer, isEcbLayer]);

  const chooseCountry = (iso3) => {
    const option = countryOptions.find((item) => item.iso3 === iso3);
    if (!option) return;
    setSelectedIso(option.iso3);
    const feature = countryFeatures.find((item) => item?.properties?.iso_a3 === iso3);
    if (feature && globeRef.current) {
      const center = getCountryCenter(feature);
      if (center) {
        globeRef.current.pointOfView({
          lat: center.lat,
          lng: center.lng,
          altitude: 1.8,
        }, 900);
      }
    }
  };

  const infrastructureAssets = Object.entries(infrastructure.health?.assets || {});
  const infrastructureReadyAssets = infrastructureAssets.filter(([, ready]) => Boolean(ready)).length;
  const infrastructureLatency = infrastructure.roundTripMs === null
    ? "—"
    : infrastructure.roundTripMs >= 1000
      ? (infrastructure.roundTripMs / 1000).toFixed(2) + " s"
      : infrastructure.roundTripMs.toFixed(0) + " ms";
  const infrastructureCheckedAt = infrastructure.checkedAt
    ? new Intl.DateTimeFormat("en-IN", { hour: "2-digit", minute: "2-digit", second: "2-digit" }).format(new Date(infrastructure.checkedAt))
    : "Not checked";
  const currentHost = typeof window !== "undefined" ? window.location.host : "Public deployment";

  const selectedIc3Complainant = IC3_2025_COMPLAINANTS.find((item) => item[1] === selectedIso);
  const selectedIc3WireDestination = IC3_2025_WIRE_DESTINATIONS.find((item) => item[1] === selectedIso);
  const selectedEcbRecord = ecbData?.countries?.find((item) => item.iso3 === selectedIso);
  const selectedFraud = countryProfile?.indicators?.fraud;
  const selectedCyber = countryProfile?.indicators?.cyber_fraud;
  const fraudRateSeries = countryProfile?.history?.fraud?.rate_per_100k || [];
  const cyberRateSeries = countryProfile?.history?.cyber_fraud?.rate_per_100k || [];
  const chartYears = [...new Set([
    ...fraudRateSeries.map((item) => item.year),
    ...cyberRateSeries.map((item) => item.year),
  ])].sort((a, b) => a - b);

  const historyOption = useMemo(() => ({
    backgroundColor: "transparent",
    animationDuration: 550,
    color: ["#54c8ff", "#a99af2"],
    tooltip: {
      trigger: "axis",
      backgroundColor: "#0b1730",
      borderColor: "#34527f",
      textStyle: { color: "#e7f1ff", fontSize: 10 },
      valueFormatter: (value) => value === null || value === undefined
        ? "Not reported"
        : Number(value).toFixed(2),
    },
    legend: {
      top: 0,
      right: 0,
      textStyle: { color: "#92a9cc", fontSize: 9 },
    },
    grid: { left: 44, right: 12, top: 36, bottom: 32 },
    xAxis: {
      type: "category",
      data: chartYears,
      axisLine: { lineStyle: { color: "#2c4369" } },
      axisLabel: { color: "#7f96bb", fontSize: 8 },
      axisTick: { show: false },
    },
    yAxis: {
      type: "value",
      name: "Per 100,000",
      nameTextStyle: { color: "#7890b7", fontSize: 8 },
      splitLine: { lineStyle: { color: "rgba(75,111,166,.16)" } },
      axisLabel: { color: "#7f96bb", fontSize: 8 },
    },
    series: [
      {
        name: "Fraud",
        type: "line",
        smooth: true,
        connectNulls: false,
        showSymbol: false,
        lineStyle: { width: 2.4 },
        areaStyle: { opacity: 0.08 },
        data: chartYears.map((yearValue) =>
          fraudRateSeries.find((item) => item.year === yearValue)?.value ?? null
        ),
      },
      {
        name: "Cyber-related",
        type: "line",
        smooth: true,
        connectNulls: false,
        showSymbol: false,
        lineStyle: { width: 2, type: "dashed" },
        data: chartYears.map((yearValue) =>
          cyberRateSeries.find((item) => item.year === yearValue)?.value ?? null
        ),
      },
    ],
  }), [chartYears.join(","), fraudRateSeries, cyberRateSeries]);

  const lastRetrieved = sourceTimestamp
    ? new Intl.DateTimeFormat("en-IN", {
        dateStyle: "medium",
        timeStyle: "short",
      }).format(new Date(sourceTimestamp))
    : "Not available";

  const metricLabel = dataLayer === "unodc_fraud"
    ? "Reported fraud"
    : dataLayer === "unodc_cyber_fraud"
      ? "Cyber-related fraud"
      : dataLayer === "ic3_complainants_2025"
        ? "IC3 foreign complainants"
        : dataLayer === "ecb_payment_fraud"
          ? "ECB fraudulent credit transfers"
          : "IC3 wire destinations";
  const valueUnit = isUnodcLayer
    ? (unit === "rate" ? "per 100,000 population" : "reported offences")
    : isEcbLayer
      ? "EUR million · half-yearly"
      : "reported records · 2025";
  const numericCoverage = activeMapCountries.filter((item) => item.value !== null && item.value !== undefined).length;
  const observationCoverage = activeMapCountries.length;
  const latestYear = isUnodcLayer
    ? mapData?.latest_year_in_result
    : isEcbLayer
      ? (ecbData?.countries || []).map((item) => item.period).sort().at(-1) || "No observation"
      : 2025;
  const totalGeoCountries = countryOptions.length;

  return (
    <div className="page-content gfi-page">
      <section className="gfi-hero">
        <div className="gfi-hero-copy">
          <div className="gfi-kicker"><span /> GLOBAL PUBLIC DATA <i /> COUNTRY-LEVEL INTELLIGENCE</div>
          <h2>Global fraud intelligence & infrastructure</h2>
          <p>One interactive Earth for country-level public fraud intelligence, source comparisons, reporting coverage and the live health of this deployment.</p>
          <div className="gfi-hero-badges">
            <span><Database size={12} /> UNODC · FBI IC3 · ECB · INTERPOL</span>
            <span><Globe size={12} /> {totalGeoCountries || "—"} countries in selector</span>
            <span><ShieldCheck size={12} /> Separate source definitions</span>
          </div>
        </div>
        <div className="gfi-source-chip">
          <span className="gfi-source-chip-dot" />
          <div><strong>PUBLIC REPORTS</strong><small>Not a live bank feed</small></div>
        </div>
      </section>

      <section className="gfi-infrastructure-strip">
        <div className="gfi-infrastructure-header">
          <div>
            <span className="gfi-section-kicker">GLOBAL INFRASTRUCTURE · LIVE DEPLOYMENT CHECK</span>
            <h3>Application service health</h3>
            <p>Hosting and API status are shown here without a second globe. The only geographic globe on this page is the country-intelligence globe below.</p>
          </div>
          <button type="button" onClick={checkInfrastructure} disabled={infrastructure.loading}>
            <RefreshCw size={13} className={infrastructure.loading ? "spin" : ""} />
            {infrastructure.loading ? "CHECKING" : "CHECK AGAIN"}
          </button>
        </div>
        <div className="gfi-infrastructure-metrics">
          <div><span>API HEALTH</span><strong className={infrastructure.status}>{infrastructure.status.toUpperCase()}</strong><small>{infrastructure.health?.project || "FraudShield AI API"}</small></div>
          <div><span>BROWSER ROUND-TRIP</span><strong>{infrastructureLatency}</strong><small>Measured from this browser</small></div>
          <div><span>HOSTING REGION</span><strong>Singapore</strong><small>Render web service region</small></div>
          <div><span>MODEL ASSETS</span><strong>{infrastructureAssets.length ? infrastructureReadyAssets + "/" + infrastructureAssets.length : "—"}</strong><small>{infrastructureAssets.length ? "Required files available" : "Awaiting API response"}</small></div>
        </div>
        <div className="gfi-infrastructure-foot">
          <span><Server size={12} /> Render · Docker web service · HTTPS</span>
          <span><Wifi size={12} /> {currentHost}</span>
          <span><Clock3 size={12} /> Last check: {infrastructureCheckedAt}</span>
          <span><Database size={12} /> {infrastructure.health?.assets?.xgboost_model ? "XGBoost model asset available" : "Model asset status unavailable"}</span>
        </div>
        {infrastructure.error && <p className="gfi-infrastructure-error">{infrastructure.error}</p>}
      </section>

      <section className="gfi-toolbar">
        <div className="gfi-control-group gfi-search-control">
          <label htmlFor="gfi-country-select">SELECT ANY COUNTRY · {countryOptions.length} AVAILABLE</label>
          <div className="gfi-select-wrap">
            <MapPin size={15} />
            <select
              id="gfi-country-select"
              value={selectedIso}
              onChange={(event) => chooseCountry(event.target.value)}
            >
              {countryOptions.map((item) => (
                <option key={item.iso3} value={item.iso3}>{item.name} · {item.iso3}</option>
              ))}
            </select>
          </div>
        </div>
        <div className="gfi-control-group">
          <label htmlFor="gfi-data-layer">DATA SOURCE / MAP LAYER</label>
          <select id="gfi-data-layer" value={dataLayer} onChange={(event) => setDataLayer(event.target.value)}>
            <option value="unodc_fraud">UNODC · Recorded fraud</option>
            <option value="unodc_cyber_fraud">UNODC · Cyber-related fraud</option>
            <option value="ic3_complainants_2025">FBI IC3 · Foreign complainants (2025)</option>
            <option value="ic3_wire_destinations_2025">FBI IC3 · Wire destinations (2025)</option>
            <option value="ecb_payment_fraud">ECB PAY · Fraudulent credit-transfer value</option>
          </select>
        </div>
        <div className="gfi-control-group">
          <label htmlFor="gfi-unit">MEASUREMENT</label>
          <select id="gfi-unit" value={unit} disabled={!isUnodcLayer} onChange={(event) => setUnit(event.target.value)}>
            <option value="rate">Rate per 100,000</option>
            <option value="count">Reported count</option>
          </select>
        </div>
        <div className="gfi-control-group">
          <label htmlFor="gfi-year">REPORTING YEAR</label>
          <select id="gfi-year" value={year} disabled={!isUnodcLayer} onChange={(event) => setYear(event.target.value)}>
            <option value="latest">Latest available per country</option>
            {Array.from({ length: 22 }, (_, index) => 2024 - index).map((yearValue) => (
              <option key={yearValue} value={String(yearValue)}>{yearValue}</option>
            ))}
          </select>
        </div>
      </section>

      <section className="gfi-globe-layout">
        <div className="gfi-globe-card">
          <div className="gfi-globe-card-head">
            <div>
              <span className="gfi-section-kicker">INTERACTIVE COUNTRY MAP</span>
              <h3>World reporting coverage</h3>
              <p>One globe · All {totalGeoCountries} selectable country areas · Drag to rotate · Scroll to zoom · Select any country for its available public records</p>
            </div>
            <div className="gfi-globe-live-indicator">
              <i className={globeStatus === "ready" ? "ready" : ""} />
              {globeStatus === "ready" ? "3D GLOBE READY" : globeStatus === "unavailable" ? "GLOBE UNAVAILABLE" : "LOADING GLOBE"}
            </div>
          </div>
          <div className="gfi-globe-viewport">
            <div className="gfi-globe-stars" aria-hidden="true" />
            <div ref={mountRef} className="gfi-globe-mount" aria-label="Interactive 3D globe with country boundaries" />
            {(globeStatus === "loading" || countryFeatures.length === 0) && (
              <div className="gfi-globe-loading">
                <Globe size={25} />
                <strong>Preparing geographic world map</strong>
                <span>Loading country boundaries and the 3D globe renderer.</span>
              </div>
            )}
            {globeStatus === "unavailable" && (
              <div className="gfi-globe-loading gfi-globe-failure">
                <AlertTriangle size={25} />
                <strong>3D renderer unavailable</strong>
                <span>Check the external globe library connection and reload this page.</span>
              </div>
            )}
            {hoveredCountry && (
              <div className="gfi-hover-country">
                <strong>{hoveredCountry.name}</strong><span>{hoveredCountry.iso3}</span>
              </div>
            )}
            <div className="gfi-globe-host-tag"><span /> RENDER HOST · SINGAPORE</div>
            <div className="gfi-globe-map-tag">{metricLabel.toUpperCase()} · {valueUnit.toUpperCase()}</div>
          </div>
          <div className="gfi-map-legend">
            <span><i className="gfi-legend-low" /> Lower listed value</span>
            <span><i className="gfi-legend-mid" /> Mid-range listed value</span>
            <span><i className="gfi-legend-high" /> Higher listed value</span>
            <span><i className="gfi-legend-missing" /> No entry in selected source</span>
          </div>
          <div className="gfi-map-summary">
            <div><strong>{numericCoverage.toLocaleString("en-IN")}</strong><span>numeric country records in this layer</span></div>
            <div><strong>{observationCoverage || "—"}</strong><span>countries listed in selected source</span></div>
            <div><strong>{latestYear ?? "—"}</strong><span>latest reporting year in this layer</span></div>
            <div><strong>{loadingMap ? "Updating" : "Loaded"}</strong><span>public source snapshot</span></div>
          </div>
          {(sourceError || mapError) && (
            <div className="gfi-error-banner">
              <AlertTriangle size={15} />
              <span>{sourceError || mapError}</span>
              <button type="button" onClick={() => loadMapData()}>Retry</button>
            </div>
          )}
        </div>

        <aside className="gfi-country-card">
          <div className="gfi-country-head">
            <div>
              <span className="gfi-section-kicker">COUNTRY PROFILE</span>
              <h3>{selectedCountryName}</h3>
              <p>{selectedIso} · Multi-source public country profile</p>
            </div>
            <span className="gfi-country-icon"><MapPin size={18} /></span>
          </div>

          {loadingProfile ? (
            <div className="gfi-profile-loading"><RefreshCw size={17} className="spin" /> Loading country profile…</div>
          ) : countryProfile?.available ? (
            <>
              <div className="gfi-country-indicator">
                <div className="gfi-country-indicator-title"><span>REPORTED FRAUD</span><small>UNODC category</small></div>
                <div className="gfi-country-metric-grid">
                  <div><strong>{observationValue(selectedFraud?.count)}</strong><span>Latest count · {selectedFraud?.count?.year ?? "—"}</span></div>
                  <div><strong>{observationValue(selectedFraud?.rate_per_100k)}</strong><span>Rate per 100,000 · {selectedFraud?.rate_per_100k?.year ?? "—"}</span></div>
                </div>
              </div>
              <div className="gfi-country-indicator violet">
                <div className="gfi-country-indicator-title"><span>CYBER-RELATED FRAUD</span><small>Separate UNODC category</small></div>
                <div className="gfi-country-metric-grid">
                  <div><strong>{observationValue(selectedCyber?.count)}</strong><span>Latest count · {selectedCyber?.count?.year ?? "—"}</span></div>
                  <div><strong>{observationValue(selectedCyber?.rate_per_100k)}</strong><span>Rate per 100,000 · {selectedCyber?.rate_per_100k?.year ?? "—"}</span></div>
                </div>
              </div>
              <div className="gfi-history-heading">
                <div><span className="gfi-section-kicker">HISTORICAL SERIES</span><strong>Reported offence rates</strong></div>
                <span>Per 100,000</span>
              </div>
              {chartYears.length ? (
                <ReactECharts option={historyOption} style={{ height: 205, width: "100%" }} notMerge lazyUpdate />
              ) : (
                <div className="gfi-no-history">No numeric historical series is available for this country.</div>
              )}
            </>
          ) : (
            <div className="gfi-no-country-data">
              <Info size={19} />
              <strong>UNODC observation unavailable</strong>
              <p>{countryProfile?.message || "No UNODC observation is currently available for this country."}</p>
              <span>This does not mean that no fraud occurred.</span>
            </div>
          )}

          <div className="gfi-country-source-section">
            <div className="gfi-country-source-head">
              <span className="gfi-section-kicker">FBI IC3 · 2025 INTERNATIONAL REPORT</span>
              <a href="https://www.ic3.gov/annualreport/reports" target="_blank" rel="noreferrer">Open report <ExternalLink size={10} /></a>
            </div>
            <div className="gfi-country-source-metrics">
              <div><strong>{selectedIc3Complainant ? formatNumber(selectedIc3Complainant[2], 0) : "Not in top 20"}</strong><span>Foreign complainant records</span></div>
              <div><strong>{selectedIc3WireDestination ? formatNumber(selectedIc3WireDestination[2], 0) : "Not in top 10"}</strong><span>Reported fraudulent wire destinations</span></div>
            </div>
            <p>These are published IC3 country tables, not the location of the crime or a complete national fraud count. Absence from a top-country table is not zero.</p>
          </div>
          <div className="gfi-country-source-section">
            <div className="gfi-country-source-head">
              <span className="gfi-section-kicker">ECB PAY · HALF-YEARLY</span>
              <a href={ECB_PAY_URL} target="_blank" rel="noreferrer">Open dataset <ExternalLink size={10} /></a>
            </div>
            <div className="gfi-country-source-metrics">
              <div><strong>{selectedEcbRecord ? formatNumber(selectedEcbRecord.value, 2) : "No observation"}</strong><span>Fraudulent credit-transfer value · EUR million</span></div>
              <div><strong>{selectedEcbRecord?.period || "—"}</strong><span>Latest available ECB reference period</span></div>
            </div>
            <p>ECB PAY covers eligible European reference areas only; this series is the value of fraudulent credit transfers sent by the payer's PSP, not a fraud-offence count.</p>
          </div>
          <div className="gfi-country-foot">
            <span><Database size={12} /> Sources: UNODC · FBI IC3 · ECB PAY</span>
            <span><Clock3 size={12} /> {isUnodcLayer || isEcbLayer ? "Retrieved: " + lastRetrieved : "Report year: 2025"}</span>
            <a href={SOURCE_URL} target="_blank" rel="noreferrer">Open source report <ExternalLink size={11} /></a>
          </div>
        </aside>
      </section>

      <section className="gfi-country-observations">
        <div className="gfi-data-section-head">
          <div>
            <span className="gfi-section-kicker">GLOBAL COUNTRY DATA · SELECTED SOURCE</span>
            <h3>{isUnodcLayer ? "Countries with UNODC observations" : isEcbLayer ? "European countries with ECB PAY observations" : "Countries in the selected FBI IC3 table"}</h3>
            <p>{isUnodcLayer
              ? "Every country returned by the selected UNODC indicator, unit and reporting-year filter."
              : isEcbLayer
                ? "Available EU national reference areas for fraudulent credit transfers sent by the payer's payment service provider."
                : dataLayer === "ic3_complainants_2025"
                  ? "The published top 20 foreign complainant countries in the FBI IC3 2025 report."
                  : "The published top 10 international destinations for reported fraudulent wire transactions in the FBI IC3 2025 report."} Select a row to open its country profile and focus the globe.</p>
          </div>
          <span className="gfi-data-count">{rankedCountries.length} country / territory records</span>
        </div>
        <div className="gfi-country-table-wrap">
          <table className="gfi-country-table">
            <thead>
              <tr><th>Rank</th><th>Country</th><th>ISO-3</th><th>{isUnodcLayer ? (unit === "rate" ? "Rate per 100,000" : "Reported count") : isEcbLayer ? "Fraudulent transfer value · EUR million" : "Published report records"}</th><th>{isEcbLayer ? "Year / period" : "Year"}</th><th>Data status</th><th>Action</th></tr>
            </thead>
            <tbody>
              {rankedCountries.map((item, index) => (
                <tr key={item.iso3} className={selectedIso === item.iso3 ? "selected" : ""}>
                  <td>{index + 1}</td>
                  <td className="gfi-table-country">{item.country || item.iso3}</td>
                  <td>{item.iso3}</td>
                  <td className="gfi-table-value">{item.value !== null && item.value !== undefined ? formatNumber(item.value, 2) : (item.value_str || "Not reported")}</td>
                  <td>{item.period || item.year || "—"}</td>
                  <td><span className={"gfi-status-pill " + (item.status === "reported" ? "reported" : "missing")}>{item.status === "reported" ? "Reported" : item.status === "suppressed" ? "Suppressed" : "Unavailable"}</span></td>
                  <td><button type="button" onClick={() => chooseCountry(item.iso3)}>View country</button></td>
                </tr>
              ))}
              {!rankedCountries.length && (
                <tr><td colSpan="7" className="gfi-empty-row">{loadingMap ? "Loading country observations…" : "No country observations are available for this selection."}</td></tr>
              )}
            </tbody>
          </table>
        </div>
        <p className="gfi-table-note">{isUnodcLayer
          ? "Values are not a like-for-like ranking when the year filter is “Latest available per country”, because reporting years may differ. Missing and suppressed values are not zero."
          : isEcbLayer
            ? "ECB values are reported in EUR millions and are not counts or per-capita rates. Reference areas without an observation are not zero."
            : "IC3 tables show only published leading countries/destinations. Absence from the top-country lists does not mean zero."}</p>
      </section>

      <section className="gfi-evidence-grid">
        <article className="gfi-evidence-card gfi-evidence-card-wide">
          <div className="gfi-data-section-head">
            <div>
              <span className="gfi-section-kicker">FBI INTERNET CRIME COMPLAINT CENTER · 2025</span>
              <h3>International complaint signals</h3>
              <p>IC3 reported complaints from more than 200 countries. The country list below is its published top 20 foreign complainant countries, not a measure of where crimes occurred.</p>
            </div>
            <a href="https://www.ic3.gov/annualreport/reports" target="_blank" rel="noreferrer">Official IC3 reports <ExternalLink size={11} /></a>
          </div>
          <div className="gfi-ic3-columns">
            <div>
              <h4>Top 20 foreign complainant countries</h4>
              <div className="gfi-ic3-table-wrap">
                <table className="gfi-country-table gfi-compact-table">
                  <thead><tr><th>Country</th><th>Complaints</th><th></th></tr></thead>
                  <tbody>
                    {IC3_2025_COMPLAINANTS.map(([name, iso3, value], index) => (
                      <tr key={iso3}>
                        <td><span className="gfi-ic3-rank">{index + 1}</span>{name}</td>
                        <td className="gfi-table-value">{formatNumber(value, 0)}</td>
                        <td><button type="button" onClick={() => chooseCountry(iso3)}>Focus</button></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
            <div>
              <h4>Reported fraudulent wire destinations</h4>
              <div className="gfi-ic3-table-wrap">
                <table className="gfi-country-table gfi-compact-table">
                  <thead><tr><th>Destination</th><th>Report value</th><th></th></tr></thead>
                  <tbody>
                    {IC3_2025_WIRE_DESTINATIONS.map(([name, iso3, value]) => (
                      <tr key={iso3}>
                        <td>{name}</td>
                        <td className="gfi-table-value">{formatNumber(value, 0)}</td>
                        <td><button type="button" onClick={() => chooseCountry(iso3)}>Focus</button></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="gfi-table-note">Destination values are reproduced from the report's 2025 chart; they are not complainant counts or monetary losses.</p>
            </div>
          </div>
        </article>

        <article className="gfi-evidence-card">
          <span className="gfi-section-kicker">EUROPEAN CENTRAL BANK · PAY</span>
          <h3>Payment-fraud statistics</h3>
          <p>The ECB PAY dataset contains fraudulent and total payment-transaction statistics collected through EU national central banks. It covers annual data since 2000 and quarterly / half-yearly series since 2022.</p>
          <p>The map layer connects one specific series: half-yearly reported value of fraudulent credit transfers sent by the payer's PSP, in EUR millions. It covers European reference areas only and is not a global fraud total.</p>
          <a href={ECB_PAY_URL} target="_blank" rel="noreferrer">Explore ECB PAY data <ExternalLink size={11} /></a>
        </article>

        <article className="gfi-evidence-card">
          <span className="gfi-section-kicker">INTERPOL · 2026 THREAT ASSESSMENT</span>
          <h3>Global financial-fraud threat context</h3>
          <div className="gfi-interpol-stat-grid">
            <div><strong>54%</strong><span>increase in fraud-related Notices and Diffusions since 2024</span></div>
            <div><strong>1,500+</strong><span>transnational fraud cases supported by INTERPOL since 2024</span></div>
            <div><strong>US$442B</strong><span>estimated global financial-fraud losses in 2025</span></div>
          </div>
          <p>These are global threat-assessment findings, not per-country reported offence counts. They provide context and must not be painted as country-level incident values.</p>
          <div className="gfi-source-links">
            <a href={INTERPOL_2026_URL} target="_blank" rel="noreferrer">Read INTERPOL summary <ExternalLink size={11} /></a>
            <a href={INTERPOL_2026_PDF_URL} target="_blank" rel="noreferrer">Open 2026 assessment <ExternalLink size={11} /></a>
          </div>
        </article>
      </section>

      <section className="gfi-information-grid">
        <article className="gfi-info-card">
          <span className="gfi-info-icon"><BarChart3 size={17} /></span>
          <div><strong>What the map measures</strong><p>{isUnodcLayer ? "Recorded offences reported by national authorities. This is not a live count of fraud events." : isEcbLayer ? "The reported EUR value of fraudulent credit transfers in the ECB PAY dataset, limited to available European reference areas." : dataLayer === "ic3_complainants_2025" ? "Foreign complainant records published by FBI IC3 in 2025. Country of complainant does not establish where a crime occurred." : "Countries shown as destinations in the FBI IC3 2025 fraudulent wire-transactions chart. These are not transaction values or losses."}</p></div>
        </article>
        <article className="gfi-info-card">
          <span className="gfi-info-icon"><Info size={17} /></span>
          <div><strong>How to interpret missing data</strong><p>Countries without an observation, or with suppressed values, are not colored as zero. Reporting definitions and completeness vary between jurisdictions.</p></div>
        </article>
        <article className="gfi-info-card">
          <span className="gfi-info-icon"><Activity size={17} /></span>
          <div><strong>Data freshness</strong><p>The endpoint retrieves a public statistical series and caches it for six hours. Reporting years are historical and can differ by country. This is not real-time financial monitoring.</p></div>
        </article>
      </section>

      <section className="gfi-provenance">
        <div className="gfi-provenance-head"><CheckCircle2 size={15} /><strong>DATA PROVENANCE & LIMITATIONS</strong></div>
        <p>
          UNODC: <a href={SOURCE_URL} target="_blank" rel="noreferrer">Other crimes (counts and rate per 100,000 population)</a>. FBI IC3: <a href="https://www.ic3.gov/annualreport/reports" target="_blank" rel="noreferrer">2025 annual report</a>. ECB: <a href={ECB_PAY_URL} target="_blank" rel="noreferrer">PAY dataset and payment-fraud series</a>. INTERPOL: <a href={INTERPOL_2026_URL} target="_blank" rel="noreferrer">2026 Global Financial Fraud Threat Assessment</a>. Reported fraud and cyber-related fraud are preserved as separate UNODC indicators and are never added together.
        </p>
        <p>
          This is the consolidated public-intelligence and deployment workspace. UNODC provides country-level recorded offences; FBI IC3 provides published international complainant and destination tables; ECB PAY provides European payment-system statistics; INTERPOL provides global threat context. These measures retain their own definitions and are not added into one fraud score.
        </p>
        <p>
          The Fraud Operations Center, transaction explorer, explainability and graph workspaces remain tied to the existing synthetic PaySim/XGBoost research data. UNODC/IC3/ECB/INTERPOL are aggregated statistical or threat-intelligence sources, not transaction-level records with the features and labels needed to run the trained model. They are not silently substituted into model predictions. No authorized live bank or payment-provider feed is connected.
        </p>
        {coverage?.country_count ? (
          <div className="gfi-coverage-foot">UNODC report coverage currently contains {coverage.country_count} country / territory entries with rate observations. {coverage.note}</div>
        ) : null}
      </section>
    </div>
  );
}
