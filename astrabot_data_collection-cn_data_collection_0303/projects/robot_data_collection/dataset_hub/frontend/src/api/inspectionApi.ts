// API client for inspection functionality

// Use relative URLs by default - works with reverse proxy routing /api/* to backend
// For development without proxy, set NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || '';

export interface InspectionType {
  type: string;
  name: string;
  description: string;
}

export interface InspectionStatus {
  status: 'idle' | 'running' | 'completed' | 'failed';
  progress?: number;
  message?: string;
  error?: string;
  startedAt?: string;
  completedAt?: string;
  elapsedSeconds?: number;
}

export interface InspectionListItem extends InspectionType {
  status: string;
  progress?: number;
  lastComputed?: string;
  last_computed?: string; // API returns snake_case
}

export interface InspectionResult {
  data: Record<string, unknown>;
  metadata: {
    computedAt: string;
    computationTime: number;
    episodesProcessed: number;
  };
}

class InspectionAPI {
  private baseUrl: string;

  constructor() {
    this.baseUrl = `${API_BASE_URL}/api/inspection`;
  }

  async computeInspection(
    datasetPath: string,
    inspectionType: string,
    forceRecompute: boolean = false
  ): Promise<{
    status: string;
    progress?: number;
    message?: string;
    startedAt?: string;
  }> {
    const response = await fetch(`${this.baseUrl}/compute`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        dataset_path: datasetPath,
        inspection_type: inspectionType,
        force_recompute: forceRecompute,
      }),
    });

    if (!response.ok) {
      throw new Error(`Failed to start inspection: ${response.statusText}`);
    }

    return response.json();
  }

  async getInspectionStatus(
    datasetPath: string,
    inspectionType: string
  ): Promise<InspectionStatus> {
    const params = new URLSearchParams({
      dataset_path: datasetPath,
      inspection_type: inspectionType,
    });

    const response = await fetch(`${this.baseUrl}/status?${params}`);

    if (!response.ok) {
      throw new Error(`Failed to get inspection status: ${response.statusText}`);
    }

    const data = await response.json();
    return {
      status: data.status,
      progress: data.progress,
      message: data.message,
      error: data.error,
      startedAt: data.started_at,
      completedAt: data.completed_at,
      elapsedSeconds: data.elapsed_seconds,
    };
  }

  async getInspectionResult(
    datasetPath: string,
    inspectionType: string
  ): Promise<InspectionResult> {
    const params = new URLSearchParams({
      dataset_path: datasetPath,
      inspection_type: inspectionType,
    });

    const response = await fetch(`${this.baseUrl}/result?${params}`);

    if (!response.ok) {
      throw new Error(`Failed to get inspection result: ${response.statusText}`);
    }

    const data = await response.json();
    return {
      data: data.data,
      metadata: {
        computedAt: data.metadata.computed_at,
        computationTime: data.metadata.computation_time,
        episodesProcessed: data.metadata.episodes_processed,
      },
    };
  }

  async listInspections(datasetPath: string): Promise<InspectionListItem[]> {
    const params = new URLSearchParams({
      dataset_path: datasetPath,
    });

    const response = await fetch(`${this.baseUrl}/list?${params}`);

    if (!response.ok) {
      throw new Error(`Failed to list inspections: ${response.statusText}`);
    }

    const data = await response.json();
    return data.map((item: InspectionListItem) => ({
      type: item.type,
      name: item.name,
      description: item.description,
      status: item.status,
      progress: item.progress,
      lastComputed: item.last_computed || item.lastComputed,
    }));
  }

  async getInspectionTypes(): Promise<InspectionType[]> {
    const response = await fetch(`${this.baseUrl}/types`);

    if (!response.ok) {
      throw new Error(`Failed to get inspection types: ${response.statusText}`);
    }

    return response.json();
  }
}

export const inspectionApi = new InspectionAPI();
