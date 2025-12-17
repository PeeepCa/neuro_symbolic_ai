import { ShieldCheck, Leaf } from 'lucide-react';

const Header = () => {
    return (
        <header className="h-16 border-b border-neutral-800 flex items-center justify-between px-8 bg-black/50 backdrop-blur-md sticky top-0 z-10">
            <div className="flex items-center space-x-4">
                <h1 className="font-medium tracking-wide text-white">Symboliq</h1>
                <span className="text-xs text-neutral-600 border border-neutral-800 px-2 py-0.5 rounded-full">v1.0 Local</span>
            </div>

            <div className="flex items-center space-x-6 text-xs font-mono">
                <div className="flex items-center space-x-2 text-neutral-400">
                    <div className="w-1.5 h-1.5 rounded-full bg-white animate-pulse"></div>
                    <span>ORCHESTRATOR: ONLINE</span>
                </div>
                <div className="flex items-center space-x-2 text-neutral-500">
                    <ShieldCheck className="w-3 h-3" />
                    <span>PRIVACY: SOVEREIGN</span>
                </div>
                <div className="flex items-center space-x-2 text-neutral-500">
                    <Leaf className="w-3 h-3" />
                    <span>ECO: 1.5B MODEL</span>
                </div>
            </div>
        </header>
    );
};

export default Header;
