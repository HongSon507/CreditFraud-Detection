/** Feature names the API expects: V1..V28 plus Amount. */
export type FeatureName = `V${number}` | "Amount";

/** One raw (unscaled) transaction, exactly the fields the API accepts. */
export type Transaction = Record<FeatureName, number>;

export interface Prediction {
  fraud_probability: number;
  is_fraud: boolean;
  threshold: number;
}

export interface BatchResponse {
  count: number;
  predictions: Prediction[];
}

export interface ModelInfo {
  model_name: string;
  trained_at_utc: string;
  threshold: number;
  feature_columns: string[];
  test_metrics: Record<string, unknown>;
}

export interface Health {
  status: string;
  model_loaded: boolean;
}

/** One scored transaction kept in the browser history. V1..V28 are deliberately NOT stored. */
export interface HistoryRecord {
  id: string;
  /** ISO 8601 timestamp. */
  ts: string;
  source: "single" | "batch";
  amount: number;
  probability: number;
  isFraud: boolean;
  threshold: number;
}
