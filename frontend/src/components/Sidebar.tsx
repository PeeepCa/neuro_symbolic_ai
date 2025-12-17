import { MessageSquare, Code2, Database, Eye, Settings } from 'lucide-react';
import { useTheme } from '../contexts/ThemeContext';

type View = 'chat' | 'database' | 'settings';

interface SidebarProps {
    onNewChat?: () => void;
    activeView?: View;
    onViewChange?: (view: View) => void;
    codeMode?: boolean;
    onCodeModeToggle?: () => void;
}

const Sidebar = ({
    onNewChat,
    activeView = 'chat',
    onViewChange,
    codeMode = false,
    onCodeModeToggle
}: SidebarProps) => {
    const { theme } = useTheme();
    const isLight = theme === 'light';

    const getButtonClass = (isActive: boolean) => {
        if (isActive) {
            return isLight
                ? "p-3 rounded-xl bg-neutral-900 text-white transition-all group relative"
                : "p-3 rounded-xl bg-white text-black transition-all group relative";
        }
        return isLight
            ? "p-3 rounded-xl text-neutral-400 hover:text-neutral-900 hover:bg-neutral-200 transition-all group relative"
            : "p-3 rounded-xl text-neutral-500 hover:text-white hover:bg-neutral-900 transition-all group relative";
    };

    const getCodeButtonClass = () => {
        if (codeMode) {
            return "p-3 rounded-xl bg-green-600 text-white transition-all group relative";
        }
        return isLight
            ? "p-3 rounded-xl text-neutral-400 hover:text-neutral-900 hover:bg-neutral-200 transition-all group relative"
            : "p-3 rounded-xl text-neutral-500 hover:text-white hover:bg-neutral-900 transition-all group relative";
    };

    return (
        <aside
            className="w-20 h-full flex flex-col items-center py-6 z-20 transition-colors"
            style={{
                backgroundColor: 'var(--bg-primary)',
                borderRight: '1px solid var(--border-color)'
            }}
        >
            <div
                className="mb-10 cursor-pointer group"
                onClick={onNewChat}
                title="New Chat"
            >
                <div className="w-12 h-12 flex items-center justify-center overflow-hidden rounded-lg transition-transform group-hover:scale-105">
                    <img
                        src="/logo.jpg"
                        alt="Logo"
                        className={`w-full h-full object-contain ${isLight ? '' : 'invert'}`}
                    />
                </div>
            </div>

            <nav className="flex-1 flex flex-col space-y-8 w-full items-center">
                <button
                    className={getButtonClass(activeView === 'chat')}
                    onClick={() => onViewChange?.('chat')}
                    title="Chat"
                >
                    <MessageSquare className="w-5 h-5" />
                </button>
                <button
                    className={getCodeButtonClass()}
                    onClick={onCodeModeToggle}
                    title={codeMode ? "Code Mode (Active)" : "Code Mode"}
                >
                    <Code2 className="w-5 h-5" />
                </button>
                <button
                    className={getButtonClass(activeView === 'database')}
                    onClick={() => onViewChange?.('database')}
                    title="Knowledge Base"
                >
                    <Database className="w-5 h-5" />
                </button>
                <button
                    className="p-3 rounded-xl text-neutral-400 cursor-not-allowed transition-all group relative opacity-30"
                    title="Vision (Coming Soon)"
                    disabled
                >
                    <Eye className="w-5 h-5" />
                </button>
            </nav>

            <button
                className={getButtonClass(activeView === 'settings')}
                onClick={() => onViewChange?.('settings')}
                title="Settings"
            >
                <Settings className="w-5 h-5" />
            </button>
        </aside>
    );
};

export default Sidebar;
