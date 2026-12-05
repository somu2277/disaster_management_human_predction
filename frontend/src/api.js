import axios from "axios";

export const API_BASE_URL =
  import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const client = axios.create({
  baseURL: API_BASE_URL,
  timeout: 45000,
});

export async function fetchHealth() {
  const { data } = await client.get("/api/health");
  return data;
}

export async function fetchResults(limit = 100, offset = 0) {
  const { data } = await client.get("/api/results", {
    params: { limit, offset },
  });
  return data;
}

export async function fetchResultDetail(id) {
  const { data } = await client.get(`/api/results/${encodeURIComponent(id)}`);
  return data;
}

export async function analyzeImage({ file, lat, lon }) {
  const form = new FormData();
  form.append("file", file);
  if (lat !== "" && lat !== null && lat !== undefined) {
    form.append("lat", String(lat));
  }
  if (lon !== "" && lon !== null && lon !== undefined) {
    form.append("lon", String(lon));
  }
  const { data } = await client.post("/api/analyze", form, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return data;
}

export function annotatedImageUrl(id) {
  return `${API_BASE_URL.replace(/\/$/, "")}/api/results/${encodeURIComponent(id)}/annotated`;
}

export async function fetchBriefing(id, includeLocation = false) {
  const { data } = await client.get(
    `/api/results/${encodeURIComponent(id)}/briefing`,
    { params: { include_location: includeLocation } }
  );
  return data;
}
