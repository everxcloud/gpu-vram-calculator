export type Precision = "fp32" | "bf16" | "fp16" | "fp8" | "int8" | "int4";
export type PresetName = "7B" | "8B" | "13B" | "34B" | "70B" | "405B";

/** Bytes per parameter for each weight precision. */
export declare const PRECISION_BYTES: Readonly<Record<Precision, number>>;
/** [billions of parameters, layers, KV dimension per layer] for each typical model size. */
export declare const PRESETS: Readonly<Record<PresetName, readonly [number, number, number]>>;
export declare const KV_CACHE_BYTES: number;
export declare const GPU_COUNTS: readonly number[];
/** [GPU name, memory per GPU in GB], from the EverXCloud GPU catalog. */
export declare const GPUS: ReadonlyArray<readonly [string, number]>;

export interface VramEstimate {
  weightsGb: number;
  kvCacheGb: number;
  overheadGb: number;
  totalGb: number;
}

export interface EstimateOptions {
  /** Context tokens (default 8192). */
  contextTokens?: number;
  /** Concurrent sequences (default 1). */
  batch?: number;
  /** Runtime overhead in percent, 0 to 100 (default 10). */
  overheadPercent?: number;
}

export interface GpuFit {
  name: string;
  vramGb: number;
  /** Number of cards (1, 2, 4 or 8) needed to hold the model. */
  count: number;
}

export declare function weightGb(billions: number, bytesPerParameter: number): number;
export declare function kvCacheGb(layers: number, kvDim: number, contextTokens: number, batch: number, bytesPerValue?: number): number;
export declare function estimateVram(billions: number, precision: Precision, layers: number, kvDim: number, options?: EstimateOptions): VramEstimate;
export declare function gpusThatFit(totalGb: number, gpus?: ReadonlyArray<readonly [string, number]>): GpuFit[];
