const rawBase = process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:5000";
export const API_BASE = rawBase.replace(/\/$/, "");

export async function fetchJson(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  let data = {};
  try {
    data = await response.json();
  } catch {
    data = {};
  }
  if (!response.ok) {
    throw new Error(data.error || `Request failed (${response.status})`);
  }
  return data;
}

export async function postJson(path, body) {
  return fetchJson(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
}

export async function postForm(path, formData) {
  return fetchJson(path, {
    method: "POST",
    body: formData
  });
}
