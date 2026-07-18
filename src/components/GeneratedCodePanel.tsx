import React, { useState } from 'react';
import { Code2, Copy, Check, Download } from 'lucide-react';

interface GeneratedCodePanelProps {
  codeString: string;
}

export default function GeneratedCodePanel({ codeString }: GeneratedCodePanelProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    navigator.clipboard.writeText(codeString);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleDownload = () => {
    const blob = new Blob([codeString], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'pallas_tpu_kernel.py';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex flex-col h-full bg-slate-950 p-4 overflow-hidden font-sans">
      {/* Panel header */}
      <div className="flex items-center justify-between pb-3 border-b border-slate-800 shrink-0">
        <div>
          <h3 className="text-sm font-mono font-bold text-slate-200 uppercase tracking-wide flex items-center gap-2">
            <Code2 className="w-4 h-4 text-cyan-400" />
            Generated JAX Pallas Kernel
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">Exactly compiled, production-ready JAX code.</p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={handleCopy}
            className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-mono font-medium rounded-lg bg-slate-900 border border-slate-800 text-slate-300 hover:text-white hover:bg-slate-800 transition-colors"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-400" />
                <span>Copied!</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" />
                <span>Copy Code</span>
              </>
            )}
          </button>
          <button
            onClick={handleDownload}
            className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-mono font-medium rounded-lg bg-slate-900 border border-slate-800 text-slate-300 hover:text-white hover:bg-slate-800 transition-colors"
            title="Download compiled .py file"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Download</span>
          </button>
        </div>
      </div>

      {/* Code Textbox Area */}
      <div className="flex-1 overflow-auto mt-4 bg-slate-950 rounded-xl border border-slate-900 shadow-inner p-4 relative font-mono text-[12px] leading-relaxed text-slate-300 select-text">
        <pre className="whitespace-pre">{codeString}</pre>
        
        {/* Background watermark */}
        <div className="absolute top-4 right-4 text-[10px] text-slate-800 font-mono select-none uppercase tracking-widest border border-slate-900 p-1 rounded">
          JAX.PALLAS.TPU7X
        </div>
      </div>

      {/* Educational Note */}
      <div className="p-3 bg-slate-900/40 border border-slate-850 rounded-lg mt-3 text-[11px] text-slate-400 leading-relaxed">
        <span className="text-amber-400 font-bold">JAX Pallas Compiling Steps:</span> This program is processed using the <span className="font-mono text-cyan-300">Pallas-to-TPU backend compiler</span> which JITs directly to lower-level TPU machine code (HLO). Double-check that your shapes align with systolic MXU (256x256) layout limits for optimal FLOPS!
      </div>
    </div>
  );
}
