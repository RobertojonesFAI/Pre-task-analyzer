// The API (the OptiPlex, behind a Cloudflare Tunnel) evaluates a task with a new route using
// either a past competition day's ERA5 reanalysis or live Open-Meteo weather forecasts. Its
// address is ?api= in the page address, else PUBLIC_API_URL at build time, else the project's own API.
// PUBLIC_API_URL="" builds a page that works alone, without the API.
const DEFAULT_API = "https://api.xcmeteo.com";
export const API = (new URLSearchParams(location.search).get("api") ?? import.meta.env.PUBLIC_API_URL ?? DEFAULT_API).replace(/\/$/, "");

let ok: Promise<boolean> | null = null;
export function apiAvailable(): Promise<boolean> {
  if (!API) return Promise.resolve(false);
  ok ??= fetch(`${API}/health`).then((r) => r.ok).catch(() => false);
  return ok;
}

export type ForecastModelInfo = {
  id: string;
  name: string;
  region: "global" | "regional";
  resolution_km: number;
  max_days: number;
  blh_source: "native" | "parcel";
  available: boolean;
};

export type ForecastModelsResponse = {
  site: string | null;
  today_utc: string;
  min_date: string;
  max_date: string;
  models: ForecastModelInfo[];
};

export type ModelPrediction = {
  id: string;
  name: string;
  region: "global" | "regional";
  resolution_km: number;
  blh_source: "native" | "parcel";
  qm_applied?: boolean;
  winner_kmh: number;
  winner_h: number | null;
  goal_share: number;
  stopped_prob?: number | null;
  weather: Record<string, number | null>;
};

export type BlendSummary = {
  n_models: number;
  mean: { winner_kmh: number; winner_h: number | null; goal_share: number; stopped_prob?: number | null };
  median: { winner_kmh: number; winner_h: number | null; goal_share: number; stopped_prob?: number | null };
  range: {
    winner_kmh: [number, number];
    winner_h: [number, number] | null;
    goal_share: [number, number];
    stopped_prob?: [number, number] | null;
  };
};

export type LegRiskLevel = "low" | "moderate" | "high" | "crux";

export type LegDiagnostic = {
  leg: number;
  from_idx: number;
  to_idx: number;
  from_name: string;
  to_name: string;
  km: number;
  bearing_deg: number;
  eta_lead_utc: string | null;
  eta_pack_utc: string | null;
  tail_ms: number | null;
  pack_tail_ms: number | null;
  cross_ms: number | null;
  wind_flt_ms: number | null;
  gust10_max_ms: number | null;
  core60_ms: number | null;
  usable_mean_m: number | null;
  usable_min_m: number | null;
  pack_usable_min_m: number | null;
  p_climb_low: number | null;
  p_climb_cruise: number | null;
  pred_landout_prob?: number | null;
  pred_landout_exposure?: number | null;
  lee_share: number | null;
  rain_max_mmh: number | null;
  mc_lead_min: number;
  mc_pack_min: number;
  unflyable: boolean;
  risk_score: number;
  risk_level: LegRiskLevel;
  is_crux: boolean;
  reasons: string[];
};

export type DifficultyInfo = {
  score: number;
  label: string;
};

export type AStarRoute = {
  coordinates: [number, number][];
  leg_paths: [number, number][][];
  total_km: number;
  straight_km: number;
  detour_pct: number;
  astar_time_min: number;
  straight_time_min: number;
  time_saved_min: number;
  risk_cost_saved_min: number;
  mean_core60_ms: number;
  min_usable_m: number | null;
  straight_min_usable_m: number | null;
  mean_p_climb_cruise: number;
  nodes_expanded: number;
  corridor_cells: number;
  leg_etas_utc?: string[];
};

export type UncertaintyBand = {
  coverage: number;
  source: string;
  winner_h: [number, number] | null;
  winner_h_90?: [number, number] | null;
  goal_share: [number, number];
  goal_share_90?: [number, number];
};

export type CivlEventInfo = {
  id?: number | string | null;
  slug: string;
  title: string;
  url: string;
  discipline?: string;
  fai_category?: string;
  date_from?: string;
  date_to?: string;
  start?: string;
  end?: string;
  country?: string;
  city?: string;
  lat?: number | null;
  lon?: number | null;
  participants_count?: number;
  dist_km?: number | null;
  nearest_site_id?: string | null;
  nearest_site_name?: string | null;
  nearest_site_km?: number | null;
};

export type FieldPresetInfo = {
  id: string;
  label: string;
  launched: number;
};

export type CivlEventsResponse = {
  events: CivlEventInfo[];
  presets: FieldPresetInfo[];
  error?: string;
};

export type FieldSummary = {
  source: "template" | "civlcomps" | "preset";
  slug?: string;
  preset?: string;
  title: string;
  url?: string;
  city?: string;
  country?: string;
  start?: string;
  end?: string;
  roster_mode?: string;
  total_listed?: number;
  confirmed_count?: number;
  pilots: number;
  elo_matched?: number;
  wprs_estimated?: number;
  class_prior_only?: number;
  field_top10: number;
  field_top30?: number;
  field_mean: number;
  field_median?: number;
  field_iqr?: number;
  class_shares: Record<string, number>;
  tier_label: string;
};

export type GaggleArrivals = {
  lead_gaggle_size: number | null;
  gaggle_size_med: number | null;
  nn_dist_km: number | null;
  solo_share: number | null;
  arrival_h: {
    winner: number;
    p25?: number;
    median?: number;
    p75?: number;
    p90?: number;
  };
  gap_min?: Record<string, number>;
};

export type FieldSpec = {
  source: "template" | "civlcomps" | "preset";
  event?: string;
  preset?: string;
};

export type AlternativeTurnpoint = {
  name: string;
  lat: number;
  lon: number;
  radius_m: number;
  type: string;
};

export type AlternativeTask = {
  id: string;
  title: string;
  source: string;
  shape: string;
  turnpoints: AlternativeTurnpoint[];
  opt_route?: [number, number][] | null;
  ss_km: number;
  route_km: number;
  winner_kmh: number;
  winner_h: number | null;
  goal_share: number;
  stopped_prob: number | null;
  difficulty: DifficultyInfo;
  in_target: boolean;
  legs: LegDiagnostic[];
  summary: string;
};

export type AlternativesResponse = {
  source: "era5" | "forecast";
  model_version?: string;
  date: string;
  target: {
    goal_min: number;
    goal_max: number;
    target_winner_h: number | null;
    shape: string;
  };
  candidates_evaluated: number;
  alternatives: AlternativeTask[];
};

export type Prediction = {
  source?: "era5" | "forecast";
  model_version?: string;
  date?: string;
  ss_km: number;
  route_km: number;
  winner_kmh: number;
  winner_h: number | null;
  goal_share: number;
  stopped_prob?: number | null;
  uncertainty?: UncertaintyBand | null;
  field_summary?: FieldSummary | null;
  gaggle_arrivals?: GaggleArrivals | null;
  difficulty?: DifficultyInfo | null;
  legs?: LegDiagnostic[];
  astar_route?: AStarRoute | null;
  window_utc: [string, string];
  weather: Record<string, number | null>;
  blend?: BlendSummary;
  models?: ModelPrediction[];
  skipped?: { id: string; reason: string }[];
};

export type WeatherRequest = {
  source: "era5" | "forecast";
  date?: string;
  models?: string[];
  weights?: Record<string, number>;
};

const modelCache = new Map<string, Promise<ForecastModelsResponse>>();
const civlListCache = new Map<string, Promise<CivlEventsResponse>>();
const civlFieldCache = new Map<string, Promise<FieldSummary>>();

export function fetchCivlEvents(site?: string): Promise<CivlEventsResponse> {
  const key = site ?? "";
  if (!civlListCache.has(key)) {
    const qs = site ? `?${new URLSearchParams({ site })}` : "";
    const p = fetch(`${API}/civlcomps/events${qs}`)
      .then(async (r) => {
        const j = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : r.statusText);
        return j as CivlEventsResponse;
      })
      .catch((err) => {
        civlListCache.delete(key);
        throw err;
      });
    civlListCache.set(key, p);
  }
  return civlListCache.get(key)!;
}

export function fetchCivlEventField(event: string): Promise<FieldSummary> {
  const key = event.trim();
  if (!civlFieldCache.has(key)) {
    const qs = new URLSearchParams({ event: key });
    const p = fetch(`${API}/civlcomps/event?${qs}`)
      .then(async (r) => {
        const j = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : r.statusText);
        return j as FieldSummary;
      })
      .catch((err) => {
        civlFieldCache.delete(key);
        throw err;
      });
    civlFieldCache.set(key, p);
  }
  return civlFieldCache.get(key)!;
}

export function fetchForecastModels(site: string, date?: string): Promise<ForecastModelsResponse> {
  const key = `${site}|${date ?? ""}`;
  if (!modelCache.has(key)) {
    const qs = new URLSearchParams({ site });
    if (date) qs.set("date", date);
    const p = fetch(`${API}/forecast/models?${qs}`)
      .then(async (r) => {
        const j = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : r.statusText);
        return j as ForecastModelsResponse;
      })
      .catch((err) => {
        modelCache.delete(key);
        throw err;
      });
    modelCache.set(key, p);
  }
  return modelCache.get(key)!;
}

export async function predictRoute(body: {
  site: string;
  template: string;
  route: [number, number, number][];
  tp_names?: string[];
  opt_route?: [number, number][];
  include_astar?: boolean;
  ss_km?: number;
  start_solar_h?: number;
  window_h?: number;
  weather?: WeatherRequest;
  field?: FieldSpec;
}): Promise<Prediction> {
  const r = await fetch(`${API}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : r.statusText);
  return j as Prediction;
}

export async function suggestAlternatives(body: {
  site: string;
  template: string;
  route?: [number, number, number][];
  tp_names?: string[];
  start_solar_h?: number;
  window_h?: number;
  weather?: WeatherRequest;
  field?: FieldSpec;
  goal_min?: number;
  goal_max?: number;
  target_winner_h?: number | null;
  shape?: "any" | "out_and_return" | "triangle" | "downwind";
  keep_takeoff?: boolean;
  keep_goal?: boolean;
  max_km?: number;
  n_alternatives?: number;
  waypoints?: [string, number, number, number | null][];
}): Promise<AlternativesResponse> {
  const r = await fetch(`${API}/alternatives`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : r.statusText);
  return j as AlternativesResponse;
}
