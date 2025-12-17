import { ShieldCheck, Leaf, Brain } from 'lucide-react';
import type { ModelInfo } from '../App';

interface HeaderProps {
    showThoughts: boolean;
    setShowThoughts: (show: boolean) => void;
    isOnline: boolean;
    lastModel: ModelInfo;
}

// Get color class based on model size (in billions)
const getEcoColor = (size: number | null): string => {
    if (size === null) return 'text-neutral-500';
    if (size < 3) return 'text-green-400';
    if (size <= 6) return 'text-orange-400';
    return 'text-red-400';
};

// Format model display text
const getModelDisplay = (model: ModelInfo): string => {
    if (model.size === null) return 'NONE';
    return `${model.size}B MODEL`;
};

const Header = ({ showThoughts, setShowThoughts, isOnline, lastModel }: HeaderProps) => {
    const ecoColor = getEcoColor(lastModel.size);
    const modelDisplay = getModelDisplay(lastModel);

    return (
        <header className="h-16 border-b border-neutral-800 flex items-center justify-between px-8 bg-black/50 backdrop-blur-md sticky top-0 z-10">
            <div className="flex items-center space-x-4">
                <h1 className="font-medium tracking-wide text-white">Symboliq</h1>
                <span className="text-xs text-neutral-600 border border-neutral-800 px-2 py-0.5 rounded-full">v1.0 Local</span>
            </div>

            <div className="flex items-center space-x-6 text-xs font-mono">
                {/* Thoughts Toggle */}
                <button
                    onClick={() => setShowThoughts(!showThoughts)}
                    className={`flex items-center space-x-2 px-3 py-1.5 rounded-lg transition-all ${showThoughts
                            ? 'bg-white text-black'
                            : 'text-neutral-500 hover:text-white hover:bg-neutral-900'
                        }`}
                    title="Toggle AI Thoughts"
                >
                    <Brain className="w-3 h-3" />
                    <span>💭 {showThoughts ? 'ON' : 'OFF'}</span>
                </button>

                {/* Orchestrator Status - Real */}
                <div className="flex items-center space-x-2 text-neutral-400">
                    <div className={`w-1.5 h-1.5 rounded-full ${isOnline ? 'bg-green-500 animate-pulse' : 'bg-red-500'}`}></div>
                    <span className={isOnline ? 'text-green-400' : 'text-red-400'}>
                        ORCHESTRATOR: {isOnline ? 'ONLINE' : 'OFFLINE'}
                    </span>
                </div>

                {/* Privacy - Static */}
                <div className="flex items-center space-x-2 text-neutral-500">
                    <ShieldCheck className="w-3 h-3" />
                    <span>PRIVACY: SOVEREIGN</span>
                </div>

                {/* Model Used - Dynamic from API */}
                <div className={`flex items-center space-x-2 ${ecoColor}`}>
                    <Leaf className="w-3 h-3" />
                    <span>ECO: {modelDisplay}</span>
                </div>
            </div>
        </header>
    );
};

export default Header;
