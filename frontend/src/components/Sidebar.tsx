import { useState, useRef, useEffect } from 'react';
import { MessageSquare, Code2, Database, Eye, Settings, Plus, ChevronDown } from 'lucide-react';
import { useTheme } from '../contexts/ThemeContext';
import type { ChatSession } from '../App';

type View = 'chat' | 'database' | 'settings';

interface SidebarProps {
    onNewChat?: () => void;
    onLoadChat?: (sessionId: string) => void;
    chatSessions?: ChatSession[];
    currentSessionId?: string | null;
    activeView?: View;
    onViewChange?: (view: View) => void;
    codeMode?: boolean;
    onCodeModeToggle?: () => void;
}

const Sidebar = ({
    onNewChat,
    onLoadChat,
    chatSessions = [],
    currentSessionId,
    activeView = 'chat',
    onViewChange,
    codeMode = false,
    onCodeModeToggle
}: SidebarProps) => {
    const { theme } = useTheme();
    const isLight = theme === 'light';
    const [showDropdown, setShowDropdown] = useState(false);
    const dropdownRef = useRef<HTMLDivElement>(null);

    // Close dropdown when clicking outside
    useEffect(() => {
        const handleClickOutside = (event: MouseEvent) => {
            if (dropdownRef.current && !dropdownRef.current.contains(event.target as Node)) {
                setShowDropdown(false);
            }
        };

        document.addEventListener('mousedown', handleClickOutside);
        return () => document.removeEventListener('mousedown', handleClickOutside);
    }, []);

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

    const handleNewChatClick = () => {
        onNewChat?.();
        setShowDropdown(false);
    };

    const handleLoadChatClick = (sessionId: string) => {
        onLoadChat?.(sessionId);
        setShowDropdown(false);
    };

    const formatDate = (date: Date) => {
        const now = new Date();
        const diff = now.getTime() - date.getTime();
        const days = Math.floor(diff / (1000 * 60 * 60 * 24));

        if (days === 0) return 'Today';
        if (days === 1) return 'Yesterday';
        if (days < 7) return `${days} days ago`;
        return date.toLocaleDateString();
    };

    return (
        <aside
            className="w-20 h-full flex flex-col items-center py-6 z-20 transition-colors"
            style={{
                backgroundColor: 'var(--bg-primary)',
                borderRight: '1px solid var(--border-color)'
            }}
        >
            {/* Logo - just decorative, no click action */}
            <div className="mb-10" title="Symboliq AI">
                <div className="w-12 h-12 flex items-center justify-center overflow-hidden rounded-lg">
                    <img
                        src="/logo.jpg"
                        alt="Logo"
                        className="w-full h-full object-contain"
                        style={{
                            filter: isLight
                                ? 'grayscale(1) contrast(1.5)'  // Crisp grayscale in light mode
                                : 'grayscale(1) contrast(1.5) invert(1)'  // Inverted for dark mode
                        }}
                    />
                </div>
            </div>

            <nav className="flex-1 flex flex-col space-y-8 w-full items-center">
                {/* Chat button with dropdown */}
                <div className="relative" ref={dropdownRef}>
                    <button
                        className={`${getButtonClass(activeView === 'chat')} flex items-center gap-1`}
                        onClick={() => setShowDropdown(!showDropdown)}
                        title="Chat History"
                    >
                        <MessageSquare className="w-5 h-5" />
                        <ChevronDown className="w-3 h-3" />
                    </button>

                    {/* Dropdown menu */}
                    {showDropdown && (
                        <div
                            className="absolute left-full top-0 ml-2 w-64 rounded-xl shadow-2xl z-50 overflow-hidden"
                            style={{
                                backgroundColor: 'var(--bg-card)',
                                border: '1px solid var(--border-color)'
                            }}
                        >
                            {/* New Chat option */}
                            <button
                                className="w-full px-4 py-3 flex items-center gap-3 hover:bg-opacity-50 transition-colors text-left"
                                style={{
                                    borderBottom: '1px solid var(--border-color)',
                                    color: 'var(--text-primary)'
                                }}
                                onClick={handleNewChatClick}
                            >
                                <Plus className="w-4 h-4" style={{ color: 'var(--text-secondary)' }} />
                                <span className="font-medium">New Chat</span>
                            </button>

                            {/* Chat history */}
                            <div className="max-h-80 overflow-y-auto">
                                {chatSessions.length === 0 ? (
                                    <div
                                        className="px-4 py-6 text-center text-sm"
                                        style={{ color: 'var(--text-muted)' }}
                                    >
                                        No chat history yet
                                    </div>
                                ) : (
                                    chatSessions.slice(0, 10).map((session) => (
                                        <button
                                            key={session.id}
                                            className={`w-full px-4 py-3 text-left transition-colors hover:bg-opacity-50 ${session.id === currentSessionId ? 'bg-opacity-20' : ''
                                                }`}
                                            style={{
                                                backgroundColor: session.id === currentSessionId
                                                    ? (isLight ? 'rgba(0,0,0,0.05)' : 'rgba(255,255,255,0.05)')
                                                    : 'transparent',
                                                borderBottom: '1px solid var(--border-color)'
                                            }}
                                            onClick={() => handleLoadChatClick(session.id)}
                                        >
                                            <div
                                                className="text-sm font-medium truncate"
                                                style={{ color: 'var(--text-primary)' }}
                                            >
                                                {session.title}
                                            </div>
                                            <div
                                                className="text-xs mt-1"
                                                style={{ color: 'var(--text-muted)' }}
                                            >
                                                {formatDate(session.updatedAt)} • {session.messages.length} messages
                                            </div>
                                        </button>
                                    ))
                                )}
                            </div>
                        </div>
                    )}
                </div>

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
