import { ShieldCheck, Leaf, Brain, Code2 } from 'lucide-react';
import type { ModelInfo } from '../App';
import { useTheme } from '../contexts/ThemeContext';

interface HeaderProps {
    showThoughts: boolean;
    setShowThoughts: (show: boolean) => void;
    isOnline: boolean;
    lastModel: ModelInfo;
    codeMode?: boolean;
}

// Get color class based on model size (in billions)
const getEcoColor = (size: number | null): string => {
    if (size === null) return 'text-neutral-500';
    if (size < 3) return 'text-green-500';
    if (size <= 6) return 'text-orange-400';
    return 'text-red-400';
};

// Format model display text
const getModelDisplay = (model: ModelInfo): string => {
    if (model.size === null) return 'NONE';
    return `${model.size}B MODEL`;
};

const Header = ({ showThoughts, setShowThoughts, isOnline, lastModel, codeMode = false }: HeaderProps) => {
    const { theme } = useTheme();
    const isLight = theme === 'light';
    const ecoColor = getEcoColor(lastModel.size);
    const modelDisplay = getModelDisplay(lastModel);

    return (
        <header
            className="h-16 flex items-center justify-between px-8 backdrop-blur-md sticky top-0 z-10 transition-colors"
            style={{
                backgroundColor: isLight ? 'rgba(255,255,255,0.8)' : 'rgba(0,0,0,0.5)',
                borderBottom: '1px solid var(--border-color)'
            }}
        >
            <div className="flex items-center space-x-4">
                <h1 className="font-medium tracking-wide" style={{ color: 'var(--text-primary)' }}>Symboliq</h1>
                <span
                    className="text-xs px-2 py-0.5 rounded-full"
                    style={{ color: 'var(--text-muted)', border: '1px solid var(--border-color)' }}
                >
                    v1.0 Local
                </span>
                {codeMode && (
                    <span className="flex items-center gap-1 text-xs text-green-500 bg-green-900/30 border border-green-700 px-2 py-0.5 rounded-full">
                        <Code2 className="w-3 h-3" />
                        Code Mode
                    </span>
                )}
            </div>

            <div className="flex items-center space-x-6 text-xs font-mono">
                {/* Thoughts Toggle */}
                {/* Thoughts Toggle */}
                <button
                    onClick={() => setShowThoughts(!showThoughts)}
                    className="flex items-center space-x-2 px-3 py-1.5 rounded-lg transition-all"
                    style={showThoughts ? {
                        backgroundColor: 'var(--text-primary)',
                        color: 'var(--bg-primary)'
                    } : {
                        color: 'var(--text-muted)'
                    }}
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
