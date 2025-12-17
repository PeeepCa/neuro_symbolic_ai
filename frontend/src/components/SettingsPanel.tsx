import { useTheme } from '../contexts/ThemeContext';
import { Moon, Sun } from 'lucide-react';

const SettingsPanel = () => {
    const { theme, toggleTheme } = useTheme();

    return (
        <div
            className="flex-1 flex flex-col h-full p-6 transition-colors"
            style={{ backgroundColor: 'var(--bg-secondary)' }}
        >
            <h1
                className="text-2xl font-semibold mb-8"
                style={{ color: 'var(--text-primary)' }}
            >
                Settings
            </h1>

            <div className="space-y-6 max-w-md">
                {/* Theme Toggle */}
                <div
                    className="rounded-xl p-4"
                    style={{ backgroundColor: 'var(--bg-card)', border: '1px solid var(--border-color)' }}
                >
                    <div className="flex items-center justify-between">
                        <div className="flex items-center gap-3">
                            {theme === 'dark' ? (
                                <Moon className="w-5 h-5" style={{ color: 'var(--text-secondary)' }} />
                            ) : (
                                <Sun className="w-5 h-5 text-yellow-500" />
                            )}
                            <div>
                                <div className="font-medium" style={{ color: 'var(--text-primary)' }}>
                                    Appearance
                                </div>
                                <div className="text-sm" style={{ color: 'var(--text-secondary)' }}>
                                    {theme === 'dark' ? 'Dark mode' : 'Light mode'}
                                </div>
                            </div>
                        </div>

                        <button
                            onClick={toggleTheme}
                            className={`
                                relative w-14 h-8 rounded-full transition-colors duration-200
                                ${theme === 'dark' ? 'bg-neutral-700' : 'bg-blue-500'}
                            `}
                        >
                            <div
                                className={`
                                    absolute top-1 w-6 h-6 rounded-full bg-white shadow-md
                                    transition-transform duration-200
                                    ${theme === 'dark' ? 'left-1' : 'left-7'}
                                `}
                            />
                        </button>
                    </div>
                </div>

                {/* More settings placeholder */}
                <div
                    className="rounded-xl p-4 opacity-50"
                    style={{ backgroundColor: 'var(--bg-card)', border: '1px solid var(--border-color)' }}
                >
                    <div className="text-sm" style={{ color: 'var(--text-muted)' }}>
                        More settings coming soon...
                    </div>
                </div>
            </div>
        </div>
    );
};

export default SettingsPanel;
