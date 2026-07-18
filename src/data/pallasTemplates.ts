import { Block } from '../types';

export const PALLAS_DOCS = {
  HBM: "HBM (High Bandwidth Memory) is the large off-chip memory of the TPU. Input arrays and final results reside here. Accessing HBM directly from Tensor Core ALU operations is impossible; data must be staged into VMEM first.",
  VMEM: "VMEM (Vector Memory) is the local, high-bandwidth scratchpad SRAM for TPU Vector and Matrix units. All tensor operations (like Matrix Multiplication or Vector Add) require operands to reside in VMEM.",
  SMEM: "SMEM (Scalar Memory) is the local, low-latency memory used by the TPU's Scalar Core. It stores loop indices, scalar variables, and pointers, separate from vector computations.",
  BLOCK_SPEC: "BlockSpec specifies how a larger HBM tensor is partitioned into tiles. It defines 'block_shape' (the size of each tile processed in VMEM) and 'index_map' (which maps the grid coordinate to the HBM coordinate).",
  DMA_START: "pl.dma_start triggers an asynchronous direct memory access transfer from HBM to VMEM or VMEM to HBM. This returns a dma_token, enabling the TPU to execute computations in parallel with memory loading.",
  DMA_WAIT: "pl.dma_wait blocks TPU execution until the asynchronous DMA transfer associated with the token completes. Crucial for avoiding race conditions before reading/writing VMEM.",
  SEMAPHORE: "TPU hardware semaphores coordinate memory synchronization. Since the DMA engine, Scalar Core, and Vector Core run asynchronously, semaphores prevent Read-After-Write (RAW) hazards in local SRAM.",
  MXU: "The TPU7x Ironwood Matrix Execution Unit (MXU) is a 256x256 systolic array. It performs a 256x256 matrix multiplication in a single cycle. Inputs must align to 256-word boundaries for 100% compute efficiency.",
  SPARSE_CORE: "The TPU7x SparseCore is a separate hardware unit specialized in high-performance sparse memory access, such as embedding table lookups, gather/scatter, and sparse indexing, bypassing the Tensor Core to save compute."
};

export const BLOCK_TEMPLATES: Omit<Block, 'id'>[] = [
  // --- MEMORY CATEGORY ---
  {
    type: 'hbm_ref',
    category: 'memory',
    name: 'HBM Global Tensor',
    description: 'Declares an input or output tensor residing in High Bandwidth Memory (HBM).',
    docQuote: PALLAS_DOCS.HBM,
    params: { name: 'A', shape: '2048, 2048', dtype: 'float32', isOutput: false }
  },
  {
    type: 'vmem_alloc',
    category: 'memory',
    name: 'Alloc VMEM Buffer',
    description: 'Allocates a tile buffer in the local Vector SRAM (VMEM) for vector computations.',
    docQuote: PALLAS_DOCS.VMEM,
    params: { name: 'a_tile', shape: '256, 256', dtype: 'float32' }
  },
  {
    type: 'smem_alloc',
    category: 'memory',
    name: 'Alloc SMEM Scalar',
    description: 'Allocates a scalar variable or counter in Scalar Memory (SMEM) for indexing and loops.',
    docQuote: PALLAS_DOCS.SMEM,
    params: { name: 'loop_idx', value: '0', dtype: 'int32' }
  },
  {
    type: 'block_spec',
    category: 'memory',
    name: 'BlockSpec Mapping',
    description: 'Defines how the global HBM tensor maps down to VMEM tile blocks over the grid.',
    docQuote: PALLAS_DOCS.BLOCK_SPEC,
    params: { tensorName: 'A', block_shape: '256, 256', index_map: 'lambda i, j: (i, j)' }
  },

  // --- DATA MOVEMENT CATEGORY ---
  {
    type: 'dma_start',
    category: 'dma',
    name: 'Async DMA Start',
    description: 'Triggers asynchronous memory transfer from global HBM to VMEM (or vice versa).',
    docQuote: PALLAS_DOCS.DMA_START,
    params: { token: 'tok_a', src: 'A', dest: 'a_tile', direction: 'HBM_TO_VMEM' }
  },
  {
    type: 'dma_wait',
    category: 'dma',
    name: 'Async DMA Wait',
    description: 'Waits for a specified asynchronous DMA transfer token to complete.',
    docQuote: PALLAS_DOCS.DMA_WAIT,
    params: { token: 'tok_a' }
  },

  // --- SYNCHRONIZATION ---
  {
    type: 'init_semaphore',
    category: 'sync',
    name: 'Init Semaphore',
    description: 'Initializes a hardware-backed TPU semaphore in SMEM with an initial counter.',
    docQuote: PALLAS_DOCS.SEMAPHORE,
    params: { name: 'sem_free', initial_value: '1' }
  },
  {
    type: 'semaphore_signal',
    category: 'sync',
    name: 'Semaphore Signal',
    description: 'Increments the specified TPU hardware semaphore to signal that a buffer is ready.',
    docQuote: PALLAS_DOCS.SEMAPHORE,
    params: { name: 'sem_free' }
  },
  {
    type: 'semaphore_wait',
    category: 'sync',
    name: 'Semaphore Wait',
    description: 'Decrements/blocks on a TPU hardware semaphore, waiting for a signal.',
    docQuote: PALLAS_DOCS.SEMAPHORE,
    params: { name: 'sem_free' }
  },

  // --- COMPUTE ---
  {
    type: 'mxu_matmul',
    category: 'compute',
    name: 'MXU MatMul (256x256)',
    description: 'Executes high-throughput matrix multiplication using TPU7x 256x256 systolic Tensor Cores.',
    docQuote: PALLAS_DOCS.MXU,
    params: { lhs: 'a_tile', rhs: 'b_tile', acc: 'out_tile' }
  },
  {
    type: 'sparse_lookup',
    category: 'compute',
    name: 'SparseCore Lookup',
    description: 'Uses SparseCore hardware units for low-latency embedding or sparse gathering into VMEM.',
    docQuote: PALLAS_DOCS.SPARSE_CORE,
    params: { indices: 'idx_tile', table: 'emb_table', dest: 'out_tile' }
  },
  {
    type: 'vector_add',
    category: 'compute',
    name: 'Vector Add',
    description: 'Executes elementwise vector addition of two VMEM buffers.',
    docQuote: PALLAS_DOCS.VMEM,
    params: { op1: 'a_tile', op2: 'b_tile', dest: 'out_tile' }
  },
  {
    type: 'vector_relu',
    category: 'compute',
    name: 'Vector ReLU',
    description: 'Applies elementwise rectified linear activation to a VMEM buffer.',
    docQuote: PALLAS_DOCS.VMEM,
    params: { src: 'out_tile', dest: 'out_tile' }
  },

  // --- META CONFIG ---
  {
    type: 'pallas_call',
    category: 'meta',
    name: 'Pallas Call Wrapper',
    description: 'Configures the top-level JAX grid execution dimensions and launches the kernel.',
    docQuote: "pl.pallas_call is the entry point for compiling and calling Pallas TPU kernels, setting up the grid, memory layouts, and launching threads.",
    params: { kernelName: 'matmul_kernel', grid: '8, 8', in_tensors: 'A, B', out_tensors: 'C' }
  }
];

export interface PresetKernel {
  id: string;
  name: string;
  tag: string;
  description: string;
  blocks: Block[];
}

export const PRESET_KERNELS: PresetKernel[] = [
  {
    id: 'gemm_256',
    name: 'TPU7x GEMM Matrix Multiplication',
    tag: 'TENSOR_CORE',
    description: 'High-performance 2048x2048 matrix multiply targeting the 256x256 systolic MXU using custom 2D BlockSpecs.',
    blocks: [
      {
        id: 'pallas_call_1',
        type: 'pallas_call',
        category: 'meta',
        name: 'Pallas Call Wrapper',
        description: 'Configures the top-level JAX grid execution dimensions and launches the kernel.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'pallas_call')!.docQuote,
        params: { kernelName: 'matmul_tpu', grid: '8, 8', in_tensors: 'A, B', out_tensors: 'C' }
      },
      {
        id: 'hbm_a',
        type: 'hbm_ref',
        category: 'memory',
        name: 'HBM Global Tensor',
        description: 'Declares an input or output tensor residing in High Bandwidth Memory (HBM).',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'hbm_ref')!.docQuote,
        params: { name: 'A', shape: '2048, 2048', dtype: 'float32', isOutput: false }
      },
      {
        id: 'hbm_b',
        type: 'hbm_ref',
        category: 'memory',
        name: 'HBM Global Tensor',
        description: 'Declares an input or output tensor residing in High Bandwidth Memory (HBM).',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'hbm_ref')!.docQuote,
        params: { name: 'B', shape: '2048, 2048', dtype: 'float32', isOutput: false }
      },
      {
        id: 'hbm_c',
        type: 'hbm_ref',
        category: 'memory',
        name: 'HBM Global Tensor',
        description: 'Declares an input or output tensor residing in High Bandwidth Memory (HBM).',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'hbm_ref')!.docQuote,
        params: { name: 'C', shape: '2048, 2048', dtype: 'float32', isOutput: true }
      },
      {
        id: 'spec_a',
        type: 'block_spec',
        category: 'memory',
        name: 'BlockSpec Mapping',
        description: 'Defines how the global HBM tensor maps down to VMEM tile blocks over the grid.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'block_spec')!.docQuote,
        params: { tensorName: 'A', block_shape: '256, 256', index_map: 'lambda i, j: (i, 0)' }
      },
      {
        id: 'spec_b',
        type: 'block_spec',
        category: 'memory',
        name: 'BlockSpec Mapping',
        description: 'Defines how the global HBM tensor maps down to VMEM tile blocks over the grid.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'block_spec')!.docQuote,
        params: { tensorName: 'B', block_shape: '256, 256', index_map: 'lambda i, j: (0, j)' }
      },
      {
        id: 'vmem_a',
        type: 'vmem_alloc',
        category: 'memory',
        name: 'Alloc VMEM Buffer',
        description: 'Allocates a tile buffer in the local Vector SRAM (VMEM) for vector computations.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'vmem_alloc')!.docQuote,
        params: { name: 'a_tile', shape: '256, 256', dtype: 'float32' }
      },
      {
        id: 'vmem_b',
        type: 'vmem_alloc',
        category: 'memory',
        name: 'Alloc VMEM Buffer',
        description: 'Allocates a tile buffer in the local Vector SRAM (VMEM) for vector computations.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'vmem_alloc')!.docQuote,
        params: { name: 'b_tile', shape: '256, 256', dtype: 'float32' }
      },
      {
        id: 'vmem_out',
        type: 'vmem_alloc',
        category: 'memory',
        name: 'Alloc VMEM Buffer',
        description: 'Allocates a tile buffer in the local Vector SRAM (VMEM) for vector computations.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'vmem_alloc')!.docQuote,
        params: { name: 'out_tile', shape: '256, 256', dtype: 'float32' }
      },
      {
        id: 'dma_start_a',
        type: 'dma_start',
        category: 'dma',
        name: 'Async DMA Start',
        description: 'Triggers asynchronous memory transfer from global HBM to VMEM (or vice versa).',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_start')!.docQuote,
        params: { token: 'tok_a', src: 'A', dest: 'a_tile', direction: 'HBM_TO_VMEM' }
      },
      {
        id: 'dma_start_b',
        type: 'dma_start',
        category: 'dma',
        name: 'Async DMA Start',
        description: 'Triggers asynchronous memory transfer from global HBM to VMEM (or vice versa).',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_start')!.docQuote,
        params: { token: 'tok_b', src: 'B', dest: 'b_tile', direction: 'HBM_TO_VMEM' }
      },
      {
        id: 'dma_wait_a',
        type: 'dma_wait',
        category: 'dma',
        name: 'Async DMA Wait',
        description: 'Waits for a specified asynchronous DMA transfer token to complete.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_wait')!.docQuote,
        params: { token: 'tok_a' }
      },
      {
        id: 'dma_wait_b',
        type: 'dma_wait',
        category: 'dma',
        name: 'Async DMA Wait',
        description: 'Waits for a specified asynchronous DMA transfer token to complete.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_wait')!.docQuote,
        params: { token: 'tok_b' }
      },
      {
        id: 'matmul_exec',
        type: 'mxu_matmul',
        category: 'compute',
        name: 'MXU MatMul (256x256)',
        description: 'Executes high-throughput matrix multiplication using TPU7x 256x256 systolic Tensor Cores.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'mxu_matmul')!.docQuote,
        params: { lhs: 'a_tile', rhs: 'b_tile', acc: 'out_tile' }
      },
      {
        id: 'dma_out_start',
        type: 'dma_start',
        category: 'dma',
        name: 'Async DMA Start',
        description: 'Triggers asynchronous memory transfer from global HBM to VMEM (or vice versa).',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_start')!.docQuote,
        params: { token: 'tok_out', src: 'out_tile', dest: 'C', direction: 'VMEM_TO_HBM' }
      },
      {
        id: 'dma_out_wait',
        type: 'dma_wait',
        category: 'dma',
        name: 'Async DMA Wait',
        description: 'Waits for a specified asynchronous DMA transfer token to complete.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_wait')!.docQuote,
        params: { token: 'tok_out' }
      }
    ]
  },
  {
    id: 'sparse_lookup_7x',
    name: 'SparseCore Embedding Lookup',
    tag: 'SPARSE_CORE',
    description: 'Accelerates embedding tables and gather lookups using the TPU7x SparseCore, feeding sparse elements to local VMEM SRAM.',
    blocks: [
      {
        id: 'pallas_call_sparse',
        type: 'pallas_call',
        category: 'meta',
        name: 'Pallas Call Wrapper',
        description: 'Configures top-level grid and dimensions.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'pallas_call')!.docQuote,
        params: { kernelName: 'sparse_emb_lookup', grid: '4', in_tensors: 'indices, emb_table', out_tensors: 'gathered' }
      },
      {
        id: 'hbm_indices',
        type: 'hbm_ref',
        category: 'memory',
        name: 'HBM Global Tensor',
        description: 'Declares indices tensor in HBM.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'hbm_ref')!.docQuote,
        params: { name: 'indices', shape: '1024', dtype: 'int32', isOutput: false }
      },
      {
        id: 'hbm_table',
        type: 'hbm_ref',
        category: 'memory',
        name: 'HBM Global Tensor',
        description: 'Declares global embedding table in HBM.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'hbm_ref')!.docQuote,
        params: { name: 'emb_table', shape: '10000, 256', dtype: 'float32', isOutput: false }
      },
      {
        id: 'hbm_gathered',
        type: 'hbm_ref',
        category: 'memory',
        name: 'HBM Global Tensor',
        description: 'Declares output tensor in HBM.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'hbm_ref')!.docQuote,
        params: { name: 'gathered', shape: '1024, 256', dtype: 'float32', isOutput: true }
      },
      {
        id: 'vmem_indices',
        type: 'vmem_alloc',
        category: 'memory',
        name: 'Alloc VMEM Buffer',
        description: 'Allocates indices workspace buffer in VMEM.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'vmem_alloc')!.docQuote,
        params: { name: 'idx_tile', shape: '256', dtype: 'int32' }
      },
      {
        id: 'vmem_dest',
        type: 'vmem_alloc',
        category: 'memory',
        name: 'Alloc VMEM Buffer',
        description: 'Allocates lookup destination in VMEM.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'vmem_alloc')!.docQuote,
        params: { name: 'out_tile', shape: '256, 256', dtype: 'float32' }
      },
      {
        id: 'dma_indices',
        type: 'dma_start',
        category: 'dma',
        name: 'Async DMA Start',
        description: 'Launches async transfer for indices.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_start')!.docQuote,
        params: { token: 'tok_idx', src: 'indices', dest: 'idx_tile', direction: 'HBM_TO_VMEM' }
      },
      {
        id: 'dma_indices_wait',
        type: 'dma_wait',
        category: 'dma',
        name: 'Async DMA Wait',
        description: 'Awaits index transfer completion.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_wait')!.docQuote,
        params: { token: 'tok_idx' }
      },
      {
        id: 'sparse_gather',
        type: 'sparse_lookup',
        category: 'compute',
        name: 'SparseCore Lookup',
        description: 'Triggers SparseCore hardware embedding lookup using indices tile.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'sparse_lookup')!.docQuote,
        params: { indices: 'idx_tile', table: 'emb_table', dest: 'out_tile' }
      },
      {
        id: 'dma_gathered_back',
        type: 'dma_start',
        category: 'dma',
        name: 'Async DMA Start',
        description: 'Transfers gathered results from VMEM back to HBM.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_start')!.docQuote,
        params: { token: 'tok_out', src: 'out_tile', dest: 'gathered', direction: 'VMEM_TO_HBM' }
      },
      {
        id: 'dma_gathered_wait',
        type: 'dma_wait',
        category: 'dma',
        name: 'Async DMA Wait',
        description: 'Awaits completion of output transfer.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_wait')!.docQuote,
        params: { token: 'tok_out' }
      }
    ]
  },
  {
    id: 'vector_add_pipelined',
    name: 'Pipelined Double-Buffered Vector Addition',
    tag: 'DOUBLE_BUFFERING',
    description: 'Shows low-level pipeline staging and synchronization blocks, allowing memory DMA of next tile while calculating current tile on Tensor Core.',
    blocks: [
      {
        id: 'pallas_call_add',
        type: 'pallas_call',
        category: 'meta',
        name: 'Pallas Call Wrapper',
        description: 'Sets up top-level kernel call structure.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'pallas_call')!.docQuote,
        params: { kernelName: 'vector_add_pipeline', grid: '16', in_tensors: 'X, Y', out_tensors: 'Z' }
      },
      {
        id: 'hbm_x',
        type: 'hbm_ref',
        category: 'memory',
        name: 'HBM Global Tensor',
        description: 'Declares input X in HBM.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'hbm_ref')!.docQuote,
        params: { name: 'X', shape: '4096', dtype: 'float32', isOutput: false }
      },
      {
        id: 'hbm_y',
        type: 'hbm_ref',
        category: 'memory',
        name: 'HBM Global Tensor',
        description: 'Declares input Y in HBM.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'hbm_ref')!.docQuote,
        params: { name: 'Y', shape: '4096', dtype: 'float32', isOutput: false }
      },
      {
        id: 'hbm_z',
        type: 'hbm_ref',
        category: 'memory',
        name: 'HBM Global Tensor',
        description: 'Declares output Z in HBM.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'hbm_ref')!.docQuote,
        params: { name: 'Z', shape: '4096', dtype: 'float32', isOutput: true }
      },
      {
        id: 'vmem_x0',
        type: 'vmem_alloc',
        category: 'memory',
        name: 'Alloc VMEM Buffer',
        description: 'Buffer X0 for pipeline staging.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'vmem_alloc')!.docQuote,
        params: { name: 'x_tile', shape: '256', dtype: 'float32' }
      },
      {
        id: 'vmem_y0',
        type: 'vmem_alloc',
        category: 'memory',
        name: 'Alloc VMEM Buffer',
        description: 'Buffer Y0 for pipeline staging.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'vmem_alloc')!.docQuote,
        params: { name: 'y_tile', shape: '256', dtype: 'float32' }
      },
      {
        id: 'vmem_z0',
        type: 'vmem_alloc',
        category: 'memory',
        name: 'Alloc VMEM Buffer',
        description: 'Buffer Z0 for computation output.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'vmem_alloc')!.docQuote,
        params: { name: 'z_tile', shape: '256', dtype: 'float32' }
      },
      {
        id: 'sem_vmem',
        type: 'init_semaphore',
        category: 'sync',
        name: 'Init Semaphore',
        description: 'Initialize VMEM protection semaphore.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'init_semaphore')!.docQuote,
        params: { name: 'vmem_sem', initial_value: '1' }
      },
      {
        id: 'sem_wait_v',
        type: 'semaphore_wait',
        category: 'sync',
        name: 'Semaphore Wait',
        description: 'Wait on synchronization semaphore.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'semaphore_wait')!.docQuote,
        params: { name: 'vmem_sem' }
      },
      {
        id: 'dma_start_x',
        type: 'dma_start',
        category: 'dma',
        name: 'Async DMA Start',
        description: 'Starts asynchronous DMA for input X.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_start')!.docQuote,
        params: { token: 'tok_x', src: 'X', dest: 'x_tile', direction: 'HBM_TO_VMEM' }
      },
      {
        id: 'dma_start_y',
        type: 'dma_start',
        category: 'dma',
        name: 'Async DMA Start',
        description: 'Starts asynchronous DMA for input Y.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_start')!.docQuote,
        params: { token: 'tok_y', src: 'Y', dest: 'y_tile', direction: 'HBM_TO_VMEM' }
      },
      {
        id: 'dma_wait_x',
        type: 'dma_wait',
        category: 'dma',
        name: 'Async DMA Wait',
        description: 'Wait for X data block.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_wait')!.docQuote,
        params: { token: 'tok_x' }
      },
      {
        id: 'dma_wait_y',
        type: 'dma_wait',
        category: 'dma',
        name: 'Async DMA Wait',
        description: 'Wait for Y data block.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_wait')!.docQuote,
        params: { token: 'tok_y' }
      },
      {
        id: 'add_exec',
        type: 'vector_add',
        category: 'compute',
        name: 'Vector Add',
        description: 'Perform parallel vector addition in the Vector Engine.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'vector_add')!.docQuote,
        params: { op1: 'x_tile', op2: 'y_tile', dest: 'z_tile' }
      },
      {
        id: 'relu_exec',
        type: 'vector_relu',
        category: 'compute',
        name: 'Vector ReLU',
        description: 'Applies ReLU to z_tile.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'vector_relu')!.docQuote,
        params: { src: 'z_tile', dest: 'z_tile' }
      },
      {
        id: 'dma_z_back',
        type: 'dma_start',
        category: 'dma',
        name: 'Async DMA Start',
        description: 'Transfers result buffer Z back to global HBM.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_start')!.docQuote,
        params: { token: 'tok_z', src: 'z_tile', dest: 'Z', direction: 'VMEM_TO_HBM' }
      },
      {
        id: 'dma_z_wait',
        type: 'dma_wait',
        category: 'dma',
        name: 'Async DMA Wait',
        description: 'Awaits completion of writeback.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'dma_wait')!.docQuote,
        params: { token: 'tok_z' }
      },
      {
        id: 'sem_signal_v',
        type: 'semaphore_signal',
        category: 'sync',
        name: 'Semaphore Signal',
        description: 'Signals buffer is free for next iteration.',
        docQuote: BLOCK_TEMPLATES.find(t => t.type === 'semaphore_signal')!.docQuote,
        params: { name: 'vmem_sem' }
      }
    ]
  }
];
