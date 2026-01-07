import { useState, useEffect } from 'react';
import { useTheme } from '../contexts/ThemeContext';
import { Moon, Sun, Database, Trash2, FileText, CheckCircle, AlertCircle, RefreshCw } from 'lucide-react';
import { listDocuments, deleteDocument, clearKnowledgeBase } from '../services/api';
import type { DocumentInfo } from '../services/api';

const SettingsPanel = () => {
    const { theme, toggleTheme } = useTheme();
    const [documents, setDocuments] = useState<DocumentInfo[]>([]);
    const [isLoading, setIsLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [successMessage, setSuccessMessage] = useState<string | null>(null);
    const [showConfirmClear, setShowConfirmClear] = useState(false);

    // Load documents on mount
    useEffect(() => {
        loadDocuments();
    }, []);

    const loadDocuments = async () => {
        setIsLoading(true);
        setError(null);
        try {
            const response = await listDocuments();
            if (response.success) {
                setDocuments(response.documents);
            }
        } catch (err) {
            console.error(err);
            setError('Failed to load documents');
        } finally {
            setIsLoading(false);
        }
    };

    const handleDelete = async (docId: string) => {
        try {
            const response = await deleteDocument(docId);
            if (response.success) {
                setSuccessMessage(`Deleted document`);
                loadDocuments(); // Refresh list
                setTimeout(() => setSuccessMessage(null), 3000);
            }
        } catch (err) {
            setError('Failed to delete document');
            setTimeout(() => setError(null), 3000);
        }
    };

    const handleClearKb = async () => {
        setIsLoading(true);
        try {
            const response = await clearKnowledgeBase();
            if (response.success) {
                setSuccessMessage('Knowledge base cleared');
                setDocuments([]);
                setShowConfirmClear(false);
                setTimeout(() => setSuccessMessage(null), 3000);
            }
        } catch (err) {
            setError('Failed to clear knowledge base');
            setTimeout(() => setError(null), 3000);
        } finally {
            setIsLoading(false);
        }
    };

    return (
        <div
            className="flex-1 flex flex-col h-full p-6 transition-colors overflow-y-auto"
            style={{ backgroundColor: 'var(--bg-secondary)' }}
        >
            <h1
                className="text-2xl font-semibold mb-8"
                style={{ color: 'var(--text-primary)' }}
            >
                Settings
            </h1>

            <div className="space-y-6 max-w-2xl">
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

                {/* Knowledge Base Management */}
                <div
                    className="rounded-xl p-4"
                    style={{ backgroundColor: 'var(--bg-card)', border: '1px solid var(--border-color)' }}
                >
                    <div className="flex items-center justify-between mb-4">
                        <div className="flex items-center gap-3">
                            <Database className="w-5 h-5 text-purple-500" />
                            <div>
                                <div className="font-medium" style={{ color: 'var(--text-primary)' }}>
                                    Knowledge Base
                                </div>
                                <div className="text-sm" style={{ color: 'var(--text-secondary)' }}>
                                    Manage ingested documents ({documents.length} files)
                                </div>
                            </div>
                        </div>
                        <button
                            onClick={loadDocuments}
                            className="p-2 rounded-lg hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors"
                            title="Refresh List"
                        >
                            <RefreshCw className={`w-4 h-4 ${isLoading ? 'animate-spin' : ''}`} style={{ color: 'var(--text-secondary)' }} />
                        </button>
                    </div>

                    {/* Alerts */}
                    {error && (
                        <div className="mb-4 p-3 rounded-lg bg-red-100 dark:bg-red-900/30 text-red-600 dark:text-red-400 text-sm flex items-center gap-2">
                            <AlertCircle className="w-4 h-4" />
                            {error}
                        </div>
                    )}
                    {successMessage && (
                        <div className="mb-4 p-3 rounded-lg bg-green-100 dark:bg-green-900/30 text-green-600 dark:text-green-400 text-sm flex items-center gap-2">
                            <CheckCircle className="w-4 h-4" />
                            {successMessage}
                        </div>
                    )}

                    {/* Document List */}
                    <div className="space-y-2 mb-4">
                        {documents.length === 0 ? (
                            <div className="text-center py-8 text-sm opacity-60" style={{ color: 'var(--text-secondary)' }}>
                                No documents ingested.
                            </div>
                        ) : (
                            <div className="max-h-60 overflow-y-auto space-y-2 pr-1 custom-scrollbar">
                                {documents.map((doc) => (
                                    <div
                                        key={doc.doc_id}
                                        className="flex items-center justify-between p-3 rounded-lg hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors group"
                                        style={{ border: '1px solid var(--border-color)' }}
                                    >
                                        <div className="flex items-center gap-3 overflow-hidden">
                                            <FileText className="w-4 h-4 shrink-0 opacity-60" style={{ color: 'var(--text-primary)' }} />
                                            <div className="truncate">
                                                <div className="text-sm font-medium truncate" style={{ color: 'var(--text-primary)' }}>
                                                    {doc.filename}
                                                </div>
                                                <div className="text-xs opacity-60" style={{ color: 'var(--text-secondary)' }}>
                                                    {doc.chunks} chunks
                                                </div>
                                            </div>
                                        </div>
                                        <button
                                            onClick={() => handleDelete(doc.doc_id)}
                                            className="p-2 rounded-lg hover:bg-red-100 dark:hover:bg-red-900/30 text-red-500 opacity-0 group-hover:opacity-100 transition-opacity"
                                            title="Delete Document"
                                        >
                                            <Trash2 className="w-4 h-4" />
                                        </button>
                                    </div>
                                ))}
                            </div>
                        )}
                    </div>

                    {/* Clear All Button */}
                    <div className="pt-4 border-t opacity-80 hover:opacity-100 transition-opacity" style={{ borderColor: 'var(--border-color)' }}>
                        {!showConfirmClear ? (
                            <button
                                onClick={() => setShowConfirmClear(true)}
                                className="text-sm text-red-500 hover:text-red-600 flex items-center gap-2"
                                disabled={documents.length === 0}
                            >
                                <Trash2 className="w-4 h-4" />
                                Clear Knowledge Base
                            </button>
                        ) : (
                            <div className="flex items-center gap-3">
                                <span className="text-sm text-red-500 font-medium">Are you sure? This cannot be undone.</span>
                                <button
                                    onClick={handleClearKb}
                                    className="px-3 py-1 rounded-lg bg-red-500 text-white text-xs hover:bg-red-600 transition-colors"
                                    disabled={isLoading}
                                >
                                    Yes, Clear All
                                </button>
                                <button
                                    onClick={() => setShowConfirmClear(false)}
                                    className="px-3 py-1 rounded-lg bg-gray-200 dark:bg-gray-700 text-xs hover:bg-gray-300 dark:hover:bg-gray-600 transition-colors"
                                    style={{ color: 'var(--text-primary)' }}
                                >
                                    Cancel
                                </button>
                            </div>
                        )}
                    </div>
                </div>
            </div>
        </div>
    );
};

export default SettingsPanel;
