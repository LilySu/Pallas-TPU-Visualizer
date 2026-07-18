export type BlockCategory = 'memory' | 'dma' | 'sync' | 'compute' | 'meta';

export interface Block {
  id: string;
  type: string;
  category: BlockCategory;
  name: string;
  description: string;
  docQuote: string;
  params: Record<string, any>;
  validationError?: string | null;
}

export interface HardwareState {
  hbmBuffers: Array<{ name: string; shape: string; dtype: string; sizeBytes: number }>;
  vmemBuffers: Array<{ name: string; shape: string; dtype: string; sizeBytes: number; status: 'empty' | 'loading' | 'ready' }>;
  smemBuffers: Array<{ name: string; shape: string; dtype: string; sizeBytes: number; status: 'empty' | 'ready' }>;
  semaphores: Array<{ name: string; value: number }>;
  activeDmaTransfers: Array<{ id: string; src: string; dest: string; progress: number }>;
  activeStepIndex: number | null;
  isRunning: boolean;
  simulationSpeed: number; // ms per step
  mxuStatus: 'idle' | 'active';
  sparseCoreStatus: 'idle' | 'active';
  activeDataPath: {
    from: 'HBM' | 'VMEM' | 'SMEM' | 'MXU' | 'SparseCore' | null;
    to: 'HBM' | 'VMEM' | 'SMEM' | 'MXU' | 'SparseCore' | null;
    label?: string;
  } | null;
}

export interface ValidationReport {
  isValid: boolean;
  errors: Array<{ blockId: string; message: string }>;
  warnings: Array<{ blockId: string; message: string }>;
}
