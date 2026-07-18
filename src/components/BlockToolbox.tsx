import React, { useState } from 'react';
import { BLOCK_TEMPLATES, PALLAS_DOCS } from '../data/pallasTemplates';
import { Block, BlockCategory } from '../types';
import { Layers, Cpu, HelpCircle, ChevronRight, Plus, Info, BookOpen } from 'lucide-react';

interface BlockToolboxProps {
  onAddBlock: (template: Omit<Block, 'id'>) => void;
}

export default function BlockToolbox({ onAddBlock }: BlockToolboxProps) {
  const [activeCategory, setActiveCategory] = useState<BlockCategory | 'all'>('all');
  const [hoveredDoc, setHoveredDoc] = useState<{ name: string; quote: string; desc: string } | null>(null);

  const categories: { id: BlockCategory | 'all'; label: string; color: string; icon: any }[] = [
    { id: 'all', label: 'All Blocks', color: 'bg-slate-700 text-slate-100', icon: Layers },
    { id: 'memory', label: 'Memory', color: 'bg-emerald-600 text-emerald-50 border-emerald-500', icon: Cpu },
    { id: 'dma', label: 'Data Movement', color: 'bg-cyan-600 text-cyan-50 border-cyan-500', icon: Layers },
    { id: 'sync', label: 'Sync / Barriers', color: 'bg-purple-600 text-purple-50 border-purple-500', icon: Layers },
    { id: 'compute', label: 'Compute Core', color: 'bg-amber-600 text-amber-50 border-amber-500', icon: Cpu },
    { id: 'meta', label: 'Pallas Config', color: 'bg-rose-600 text-rose-50 border-rose-500', icon: Layers },
  ];

  const filteredTemplates = activeCategory === 'all'
    ? BLOCK_TEMPLATES
    : BLOCK_TEMPLATES.filter(t => t.category === activeCategory);

  const getCategoryTheme = (cat: BlockCategory) => {
    switch (cat) {
      case 'memory': return { bg: 'bg-emerald-950/40 hover:bg-emerald-900/40', border: 'border-emerald-500/50 hover:border-emerald-500', text: 'text-emerald-400', badge: 'bg-emerald-500/20 text-emerald-300' };
      case 'dma': return { bg: 'bg-cyan-950/40 hover:bg-cyan-900/40', border: 'border-cyan-500/50 hover:border-cyan-500', text: 'text-cyan-400', badge: 'bg-cyan-500/20 text-cyan-300' };
      case 'sync': return { bg: 'bg-purple-950/40 hover:bg-purple-900/40', border: 'border-purple-500/50 hover:border-purple-500', text: 'text-purple-400', badge: 'bg-purple-500/20 text-purple-300' };
      case 'compute': return { bg: 'bg-amber-950/40 hover:bg-amber-900/40', border: 'border-amber-500/50 hover:border-amber-500', text: 'text-amber-400', badge: 'bg-amber-500/20 text-amber-300' };
      case 'meta': return { bg: 'bg-rose-950/40 hover:bg-rose-900/40', border: 'border-rose-500/50 hover:border-rose-500', text: 'text-rose-400', badge: 'bg-rose-500/20 text-rose-300' };
    }
  };

  const handleDragStart = (e: React.DragEvent, template: Omit<Block, 'id'>) => {
    e.dataTransfer.setData('text/plain', JSON.stringify(template));
    e.dataTransfer.effectAllowed = 'copy';
  };

  return (
    <div id="block-toolbox" className="flex flex-col h-full bg-slate-900 border-r border-slate-800">
      {/* Category Tabs */}
      <div className="p-3 border-b border-slate-800 bg-slate-950">
        <h3 className="text-xs font-mono font-medium text-slate-400 tracking-wider uppercase mb-2">Categories</h3>
        <div className="grid grid-cols-2 gap-1.5">
          {categories.map((cat) => {
            const Icon = cat.icon;
            const isSelected = activeCategory === cat.id;
            return (
              <button
                key={cat.id}
                onClick={() => setActiveCategory(cat.id)}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded-md transition-all ${
                  isSelected
                    ? 'bg-slate-700 text-white border border-slate-600 shadow-md shadow-black/30'
                    : 'bg-slate-800/60 text-slate-400 hover:text-slate-200 border border-transparent hover:bg-slate-850'
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span className="truncate">{cat.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Block List */}
      <div className="flex-1 overflow-y-auto p-3 space-y-2.5">
        <div className="flex items-center justify-between">
          <h3 className="text-xs font-mono font-medium text-slate-400 tracking-wider uppercase">Pallas Primitives</h3>
          <span className="text-[10px] text-slate-500 font-mono">Drag or click to insert</span>
        </div>

        <div className="space-y-3">
          {filteredTemplates.map((tmpl, idx) => {
            const theme = getCategoryTheme(tmpl.category);
            return (
              <div
                key={idx}
                draggable
                onDragStart={(e) => handleDragStart(e, tmpl)}
                onMouseEnter={() => setHoveredDoc({ name: tmpl.name, quote: tmpl.docQuote, desc: tmpl.description })}
                onMouseLeave={() => setHoveredDoc(null)}
                className={`relative group cursor-grab active:cursor-grabbing p-3 rounded-lg border bg-slate-950/60 transition-all ${theme.bg} ${theme.border} hover:scale-[1.01] hover:shadow-lg`}
              >
                {/* Scratch Notch representation */}
                <div className="absolute top-0 left-6 w-5 h-1.5 bg-slate-900 rounded-b border-x border-b border-slate-800"></div>

                <div className="flex items-start justify-between gap-2 pt-1">
                  <div>
                    <span className={`inline-block px-1.5 py-0.5 text-[9px] font-mono font-bold rounded ${theme.badge} uppercase tracking-wider mb-1`}>
                      {tmpl.category}
                    </span>
                    <h4 className="text-xs font-semibold text-slate-200 flex items-center gap-1">
                      {tmpl.name}
                    </h4>
                    <p className="text-[10px] text-slate-400 mt-1 leading-relaxed">
                      {tmpl.description}
                    </p>
                  </div>
                  <button
                    onClick={() => onAddBlock(tmpl)}
                    className={`p-1 rounded-md transition-colors ${theme.badge} hover:opacity-80 shrink-0`}
                    title="Add to kernel pipeline"
                  >
                    <Plus className="w-3 h-3" />
                  </button>
                </div>

                {/* Bottom Notch extension preview */}
                <div className={`absolute -bottom-1 left-6 w-5 h-1 bg-inherit rounded-b border-x border-b border-slate-800 hidden group-hover:block`}></div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Docs Quick Reference Pane */}
      <div className="p-3 bg-slate-950 border-t border-slate-800 min-h-[140px] flex flex-col justify-between">
        {hoveredDoc ? (
          <div className="animate-fade-in space-y-1.5">
            <div className="flex items-center gap-1 text-slate-300">
              <BookOpen className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
              <span className="text-xs font-mono font-semibold truncate">{hoveredDoc.name}</span>
            </div>
            <p className="text-[10px] text-slate-400 leading-relaxed italic border-l-2 border-slate-700 pl-2">
              "{hoveredDoc.quote}"
            </p>
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center py-6 text-slate-500 text-center space-y-2">
            <Info className="w-5 h-5 opacity-40 text-cyan-500" />
            <p className="text-[10px] leading-relaxed max-w-[200px]">
              Hover over blocks to read direct quotes from the official JAX Pallas TPU compiler specifications.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
