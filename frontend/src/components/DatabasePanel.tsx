import { useState, useRef, useEffect } from 'react';
import { Upload, FolderUp, Database, FileText, Trash2, Loader2 } from 'lucide-react';
import { getStats, ingestFile, clearKnowledgeBase, listDocuments, deleteDocument, type StatsResponse, type DocumentInfo } from '../services/api';

const DatabasePanel = () => {
    const [stats, setStats] = useState<StatsResponse | null>(null);
    const [documents, setDocuments] = useState<DocumentInfo[]>([]);
    const [isLoading, setIsLoading] = useState(false);
    const [uploadStatus, setUploadStatus] = useState<string | null>(null);
    const fileInputRef = useRef<HTMLInputElement>(null);
    const folderInputRef = useRef<HTMLInputElement>(null);

    // Load stats and documents on mount
    useEffect(() => {
        loadStats();
        loadDocuments();
    }, []);

    const loadStats = async () => {
        try {
            const response = await getStats();
            setStats(response);
        } catch (error) {
            console.error('Failed to load stats:', error);
        }
    };

    const loadDocuments = async () => {
        try {
            const response = await listDocuments();
            if (response.success) {
                setDocuments(response.documents);
            }
        } catch (error) {
            console.error('Failed to load documents:', error);
        }
    };

    const handleFileUpload = async (files: FileList | null) => {
        if (!files || files.length === 0) return;

        setIsLoading(true);
        setUploadStatus(null);

        try {
            let successCount = 0;
            let failCount = 0;

            for (const file of Array.from(files)) {
                try {
                    const result = await ingestFile(file);
                    if (result.success) {
                        successCount++;
                        // Refresh documents list from server
                        await loadDocuments();
                    } else {
                        failCount++;
                    }
                } catch {
                    failCount++;
                }
            }

            if (failCount === 0) {
                setUploadStatus(`✅ Successfully indexed ${successCount} file(s)`);
            } else {
                setUploadStatus(`⚠️ Indexed ${successCount}, failed ${failCount}`);
            }

            // Refresh stats
            await loadStats();
        } catch (error) {
            setUploadStatus('❌ Upload failed');
            console.error('Upload error:', error);
        } finally {
            setIsLoading(false);
        }
    };

    const handleRemoveDocument = async (docId: string) => {
        setIsLoading(true);
        try {
            const result = await deleteDocument(docId);
            if (result.success) {
                setUploadStatus(`✅ Deleted document (${result.chunks_deleted} chunks)`);
                await loadDocuments();
                await loadStats();
            } else {
                setUploadStatus('❌ Failed to delete document');
            }
        } catch (error) {
            console.error('Delete error:', error);
            setUploadStatus('❌ Failed to delete document');
        } finally {
            setIsLoading(false);
        }
    };

    const handleClearAll = async () => {
        if (!confirm('Are you sure you want to clear all documents from the knowledge base?')) {
            return;
        }

        setIsLoading(true);
        try {
            const result = await clearKnowledgeBase();
            if (result.success) {
                setDocuments([]);
                setUploadStatus('Knowledge base cleared successfully');
                await loadStats();
            } else {
                setUploadStatus(`Failed to clear: ${result.error || 'Unknown error'}`);
            }
        } catch (error) {
            console.error('Failed to clear knowledge base:', error);
            setUploadStatus('Failed to clear knowledge base');
        } finally {
            setIsLoading(false);
        }
    };

    return (
        <div
            className="flex-1 flex flex-col h-full p-6 overflow-auto transition-colors"
            style={{ backgroundColor: 'var(--bg-secondary)' }}
        >
            <h1
                className="text-2xl font-semibold mb-2"
                style={{ color: 'var(--text-primary)' }}
            >
                Knowledge Base
            </h1>
            <p className="text-sm mb-6" style={{ color: 'var(--text-secondary)' }}>
                Manage documents indexed for RAG retrieval
            </p>

            {/* Stats Card */}
            <div
                className="rounded-xl p-4 mb-6"
                style={{ backgroundColor: 'var(--bg-card)', border: '1px solid var(--border-color)' }}
            >
                <div className="flex items-center gap-3 mb-3">
                    <Database className="w-5 h-5 text-blue-500" />
                    <span className="font-medium" style={{ color: 'var(--text-primary)' }}>Index Statistics</span>
                </div>
                <div className="grid grid-cols-2 gap-4 text-sm">
                    <div>
                        <div style={{ color: 'var(--text-secondary)' }}>Total Vectors</div>
                        <div className="font-medium" style={{ color: 'var(--text-primary)' }}>
                            {stats?.knowledge_base?.total_vectors ?? 0}
                        </div>
                    </div>
                    <div>
                        <div style={{ color: 'var(--text-secondary)' }}>Dimensions</div>
                        <div className="font-medium" style={{ color: 'var(--text-primary)' }}>
                            {stats?.knowledge_base?.dimension ?? 384}
                        </div>
                    </div>
                </div>
            </div>

            {/* Upload Section */}
            <div className="flex gap-3 mb-6">
                <input
                    type="file"
                    ref={fileInputRef}
                    className="hidden"
                    multiple
                    accept=".txt,.md,.pdf,.json,.yaml,.yml,.py,.js,.ts,.html,.css"
                    onChange={(e) => handleFileUpload(e.target.files)}
                />
                <input
                    type="file"
                    ref={folderInputRef}
                    className="hidden"
                    multiple
                    // @ts-expect-error webkitdirectory is not in types
                    webkitdirectory=""
                    onChange={(e) => handleFileUpload(e.target.files)}
                />

                <button
                    onClick={() => fileInputRef.current?.click()}
                    disabled={isLoading}
                    className="flex items-center gap-2 px-4 py-2 bg-blue-600 hover:bg-blue-500 
                               text-white rounded-lg transition-colors disabled:opacity-50"
                >
                    {isLoading ? (
                        <Loader2 className="w-4 h-4 animate-spin" />
                    ) : (
                        <Upload className="w-4 h-4" />
                    )}
                    Upload Files
                </button>

                <button
                    onClick={() => folderInputRef.current?.click()}
                    disabled={isLoading}
                    className="flex items-center gap-2 px-4 py-2 bg-neutral-800 hover:bg-neutral-700 
                               text-white rounded-lg transition-colors disabled:opacity-50"
                >
                    <FolderUp className="w-4 h-4" />
                    Upload Folder
                </button>

                <button
                    onClick={handleClearAll}
                    disabled={isLoading || (stats?.knowledge_base?.total_vectors === 0)}
                    className="flex items-center gap-2 px-4 py-2 bg-red-600 hover:bg-red-500 
                               text-white rounded-lg transition-colors disabled:opacity-50 ml-auto"
                >
                    <Trash2 className="w-4 h-4" />
                    Clear All
                </button>
            </div>

            {/* Upload Status */}
            {uploadStatus && (
                <div
                    className="rounded-lg p-3 mb-6 text-sm"
                    style={{ backgroundColor: 'var(--bg-card)', border: '1px solid var(--border-color)', color: 'var(--text-primary)' }}
                >
                    {uploadStatus}
                </div>
            )}

            {/* Documents List */}
            <div className="flex-1">
                <h2 className="font-medium mb-3" style={{ color: 'var(--text-primary)' }}>Indexed Documents</h2>

                {documents.length === 0 ? (
                    <div className="text-sm py-8 text-center" style={{ color: 'var(--text-secondary)' }}>
                        No documents indexed yet. Upload files to get started.
                    </div>
                ) : (
                    <div className="space-y-2">
                        {documents.map((doc) => (
                            <div
                                key={doc.doc_id}
                                className="flex items-center justify-between rounded-lg p-3"
                                style={{ backgroundColor: 'var(--bg-card)', border: '1px solid var(--border-color)' }}
                            >
                                <div className="flex items-center gap-3">
                                    <FileText className="w-4 h-4" style={{ color: 'var(--text-secondary)' }} />
                                    <div>
                                        <div className="text-sm" style={{ color: 'var(--text-primary)' }}>{doc.filename}</div>
                                        <div className="text-xs" style={{ color: 'var(--text-secondary)' }}>
                                            {doc.chunks} chunks
                                        </div>
                                    </div>
                                </div>
                                <button
                                    onClick={() => handleRemoveDocument(doc.doc_id)}
                                    className="p-2 hover:text-red-400 transition-colors disabled:opacity-50"
                                    style={{ color: 'var(--text-secondary)' }}
                                    disabled={isLoading}
                                >
                                    <Trash2 className="w-4 h-4" />
                                </button>
                            </div>
                        ))}
                    </div>
                )}
            </div>
        </div>
    );
};

export default DatabasePanel;
