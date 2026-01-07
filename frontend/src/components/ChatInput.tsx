import { useState, useRef, useEffect } from 'react';
import { sendMessage, sendMessageStream, learn, search, listTools, readFile, listDirectory, performOCR, describeImage, uploadFile, readDocument } from '../services/api';

export interface Message {
    id: string;
    role: 'user' | 'assistant' | 'system';
    content: string;
    timestamp: Date;
    thought?: string;
    intent?: string;
}

interface AttachedFile {
    file: File;
    preview?: string;
    type: 'image' | 'document';
}

interface ChatInputProps {
    onSendMessage: (role: 'user' | 'assistant' | 'system', content: string, thought?: string, modelInfo?: { name?: string; size?: number }) => void;
    onUpdateMessage?: (content: string) => void;  // For streaming updates
    isLoading: boolean;
    setIsLoading: (loading: boolean) => void;
    showThoughts: boolean;
    messages: Message[];
    onModelDetected?: (model: string, size: number | null) => void;
}

const HELP_TEXT = `**Available Commands:**

**Memory & Learning**
• \`/learn <text>\` - Teach the AI a new fact (saves to long-term memory)
• \`/search <query>\` - Search the knowledge base
• \`/stats\` - Show system statistics

**File Operations**
• \`/read <file_path>\` - Read and display file contents
• \`/list [directory]\` - List directory contents (default: current directory)
• **+ button** - Attach images or documents to your message

**System**
• \`/think <message>\` - Show AI's reasoning process for this message
• \`/tools\` - List all available MCP tools
• \`/clear\` - Clear chat history
• \`/help\` - Show this help message

**Tips:**
• Use the 💭 toggle in the header to always show AI thoughts
• Attach images with the + button for OCR text extraction
• Type normally to chat with Symboliq`;


const ChatInput = ({ onSendMessage, onUpdateMessage, onModelDetected, isLoading, setIsLoading, showThoughts, messages }: ChatInputProps) => {
    // Build history from messages for API calls (limited to last 5 for performance)
    const buildHistory = () => {
        return messages
            .filter(m => m.role === 'user' || m.role === 'assistant')
            .slice(-5)
            .map(m => ({ role: m.role, content: m.content }));
    };
    const [input, setInput] = useState('');
    const [attachedFiles, setAttachedFiles] = useState<AttachedFile[]>([]);
    const [isUploading, setIsUploading] = useState(false);
    const [showAttachMenu, setShowAttachMenu] = useState(false);
    const [showCameraModal, setShowCameraModal] = useState(false);
    const [cameraStream, setCameraStream] = useState<MediaStream | null>(null);
    const fileInputRef = useRef<HTMLInputElement>(null);
    const videoRef = useRef<HTMLVideoElement>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const menuRef = useRef<HTMLDivElement>(null);

    // Close menu when clicking outside
    useEffect(() => {
        const handleClickOutside = (event: MouseEvent) => {
            if (menuRef.current && !menuRef.current.contains(event.target as Node)) {
                setShowAttachMenu(false);
            }
        };
        document.addEventListener('mousedown', handleClickOutside);
        return () => document.removeEventListener('mousedown', handleClickOutside);
    }, []);

    // Cleanup camera stream when modal closes
    useEffect(() => {
        if (!showCameraModal && cameraStream) {
            cameraStream.getTracks().forEach(track => track.stop());
            setCameraStream(null);
        }
    }, [showCameraModal, cameraStream]);

    const startCamera = async () => {
        console.log('Starting camera...');
        setShowAttachMenu(false);

        // Check if mediaDevices is available
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            console.error('Camera API not available');
            alert('Camera is not supported in this browser/app.');
            return;
        }

        try {
            console.log('Requesting camera permission...');
            // Use simpler constraints for better compatibility
            const stream = await navigator.mediaDevices.getUserMedia({
                video: true,
                audio: false
            });
            console.log('Camera stream obtained:', stream);
            setCameraStream(stream);
            setShowCameraModal(true);

            // Attach stream to video element after modal opens
            setTimeout(() => {
                console.log('Attaching stream to video element...');
                if (videoRef.current) {
                    videoRef.current.srcObject = stream;
                    videoRef.current.play().catch(e => console.error('Video play error:', e));
                } else {
                    console.error('Video ref not available');
                }
            }, 200);
        } catch (error: unknown) {
            console.error('Failed to access camera:', error);
            const errorMessage = error instanceof Error ? error.message : 'Unknown error';
            alert(`Could not access camera: ${errorMessage}\n\nPlease ensure camera permissions are granted in System Preferences > Privacy & Security > Camera.`);
        }
    };

    const capturePhoto = () => {
        if (!videoRef.current || !canvasRef.current) return;

        const video = videoRef.current;
        const canvas = canvasRef.current;
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        const ctx = canvas.getContext('2d');
        if (!ctx) return;

        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

        canvas.toBlob((blob) => {
            if (blob) {
                const file = new File([blob], `photo_${Date.now()}.jpg`, { type: 'image/jpeg' });
                const preview = URL.createObjectURL(blob);
                setAttachedFiles(prev => [...prev, { file, preview, type: 'image' }]);
            }
            // Close modal and stop camera
            setShowCameraModal(false);
        }, 'image/jpeg', 0.9);
    };

    const closeCameraModal = () => {
        setShowCameraModal(false);
    };

    const isImageFile = (file: File): boolean => {
        return file.type.startsWith('image/');
    };

    const handleFileSelect = async (e: React.ChangeEvent<HTMLInputElement>) => {
        const files = e.target.files;
        if (!files || files.length === 0) return;

        const newFiles: AttachedFile[] = [];

        for (let i = 0; i < files.length; i++) {
            const file = files[i];
            const isImage = isImageFile(file);

            let preview: string | undefined;
            if (isImage) {
                preview = URL.createObjectURL(file);
            }

            newFiles.push({
                file,
                preview,
                type: isImage ? 'image' : 'document'
            });
        }

        setAttachedFiles(prev => [...prev, ...newFiles]);

        // Reset file input
        if (fileInputRef.current) {
            fileInputRef.current.value = '';
        }
    };

    const removeFile = (index: number) => {
        setAttachedFiles(prev => {
            const newFiles = [...prev];
            if (newFiles[index].preview) {
                URL.revokeObjectURL(newFiles[index].preview!);
            }
            newFiles.splice(index, 1);
            return newFiles;
        });
    };

    /**
     * Check if user message indicates text extraction intent (OCR path).
     * Returns true for text extraction, false for image understanding (vision path).
     */
    const isTextExtractionIntent = (message: string): boolean => {
        const textKeywords = [
            'extract', 'read text', 'ocr', 'letters', 'words',
            'what does it say', 'transcribe', 'text in', 'text from',
            'read the', 'copy text', 'get text'
        ];
        const lowerMessage = message.toLowerCase();
        return textKeywords.some(kw => lowerMessage.includes(kw));
    };

    const processFiles = async (userMessage: string): Promise<string> => {
        if (attachedFiles.length === 0) return '';

        setIsUploading(true);
        let fileContext = '';
        const useOCR = isTextExtractionIntent(userMessage);

        try {
            for (const attached of attachedFiles) {
                if (attached.type === 'image') {
                    // Upload file for backend persistent access
                    try {
                        const uploadRes = await uploadFile(attached.file);
                        if (uploadRes.success) {
                            fileContext += `\n\n[Image Uploaded: ${uploadRes.file_path}]`;
                        }
                    } catch (e) {
                        console.error("Failed to upload image:", e);
                    }

                    if (useOCR) {
                        // Text extraction path: Use OCR
                        const ocrResult = await performOCR(attached.file);
                        if (ocrResult.success && ocrResult.text) {
                            fileContext += `\n\n📷 **Image: ${attached.file.name}**\nExtracted text:\n\`\`\`\n${ocrResult.text}\n\`\`\``;
                        } else {
                            fileContext += `\n\n📷 **Image: ${attached.file.name}**\n(No text detected)`;
                        }
                    } else {
                        // Image understanding path: Use vision model
                        try {
                            const visionResult = await describeImage(attached.file, userMessage);
                            if (visionResult.success && visionResult.description) {
                                fileContext += `\n\n📷 **Image: ${attached.file.name}**\nImage analysis:\n${visionResult.description}`;
                            } else {
                                fileContext += `\n\n📷 **Image: ${attached.file.name}**\n(Vision analysis failed: ${visionResult.error || 'Unknown error'})`;
                            }
                        } catch (visionError) {
                            console.error('Vision model error:', visionError);
                            // Fallback to OCR if vision fails
                            const ocrResult = await performOCR(attached.file);
                            if (ocrResult.success && ocrResult.text) {
                                fileContext += `\n\n📷 **Image: ${attached.file.name}**\nExtracted text:\n\`\`\`\n${ocrResult.text}\n\`\`\``;
                            } else {
                                fileContext += `\n\n📷 **Image: ${attached.file.name}**\n(Could not analyze image)`;
                            }
                        }
                    }
                } else {
                    // Document processing with Hybrid Routing
                    // Try to read directly first (Reader Adapter), fall back to Ingest+RAG
                    try {
                        const readResult = await readDocument(attached.file, userMessage, 60); // 60s timeout

                        if (readResult.success) {
                            if (readResult.method === 'reader_adapter') {
                                // Reader adapter succeeded - include document summary/answer inline
                                const preview = readResult.response && readResult.response.length > 500
                                    ? readResult.response.substring(0, 500) + '...'
                                    : readResult.response;
                                fileContext += `\n\n📖 **Document: ${attached.file.name}** (Read directly)\n${preview}`;
                            } else {
                                // Fell back to KB ingestion (Timeout or failure)
                                // The user's query will now be answered via RAG using the ingested chunks
                                fileContext += `\n\n📄 **Document: ${attached.file.name}**\n(Document too large for direct reading. Added ${readResult.chunks} chunks to knowledge base. Answering via RAG...)`;
                            }
                        } else {
                            fileContext += `\n\n📄 **Document: ${attached.file.name}**\n(Failed to process: ${readResult.error})`;
                        }
                    } catch (e) {
                        console.error("Document reading failed:", e);
                        fileContext += `\n\n📄 **Document: ${attached.file.name}**\n(Error reading document)`;
                    }
                }
            }
        } finally {
            setIsUploading(false);
            // Clear attached files after processing
            attachedFiles.forEach(f => f.preview && URL.revokeObjectURL(f.preview));
            setAttachedFiles([]);
        }

        return fileContext;
    };

    const handleSubmit = async () => {
        if ((!input.trim() && attachedFiles.length === 0) || isLoading || isUploading) return;

        const userMessage = input.trim();
        setInput('');

        // Parse commands
        if (userMessage.startsWith('/') && attachedFiles.length === 0) {
            const [command, ...args] = userMessage.split(' ');
            const commandArg = args.join(' ');

            switch (command.toLowerCase()) {
                case '/help':
                    onSendMessage('user', userMessage);
                    onSendMessage('system', HELP_TEXT);
                    return;

                case '/clear':
                    window.location.reload();
                    return;

                case '/think':
                    if (!commandArg) {
                        onSendMessage('user', userMessage);
                        onSendMessage('system', 'Usage: `/think <your message>` - Shows AI reasoning for your message');
                        return;
                    }
                    // Fall through to send with thoughts enabled
                    onSendMessage('user', `/think ${commandArg}`);
                    setIsLoading(true);
                    try {
                        const response = await sendMessage(commandArg, { showThoughts: true, history: buildHistory() });
                        // Ensure result is a string
                        let aiContent: string;
                        if (response.result === null || response.result === undefined) {
                            aiContent = response.error || 'No response';
                        } else if (typeof response.result === 'string') {
                            aiContent = response.result;
                        } else {
                            aiContent = JSON.stringify(response.result, null, 2);
                        }
                        if (response.thought) {
                            aiContent = `💭 **Thinking:**\n${response.thought}\n\n**Response:**\n${aiContent}`;
                        }
                        onSendMessage('assistant', aiContent, undefined, { name: response.model_name, size: response.model_size });
                    } catch (error) {
                        console.error("Failed to send message", error);
                        onSendMessage('assistant', 'Sorry, I encountered an error. Please try again.');
                    } finally {
                        setIsLoading(false);
                    }
                    return;

                case '/learn':
                    if (!commandArg) {
                        onSendMessage('user', userMessage);
                        onSendMessage('system', 'Usage: `/learn <text>` - Teach the AI a new fact');
                        return;
                    }
                    onSendMessage('user', userMessage);
                    setIsLoading(true);
                    try {
                        const response = await learn(commandArg);
                        if (response.success) {
                            onSendMessage('system', `✓ Text learned successfully!\nDocument ID: ${response.doc_id}\nChunks: ${response.chunks}`);
                        } else {
                            onSendMessage('system', `Error: ${response.error}`);
                        }
                    } catch (error) {
                        console.error("Learn error:", error);
                        onSendMessage('system', 'Failed to learn text. Please try again.');
                    } finally {
                        setIsLoading(false);
                    }
                    return;

                case '/search':
                    if (!commandArg) {
                        onSendMessage('user', userMessage);
                        onSendMessage('system', 'Usage: `/search <query>` - Search the knowledge base');
                        return;
                    }
                    onSendMessage('user', userMessage);
                    setIsLoading(true);
                    try {
                        const response = await search(commandArg);
                        if (response.success && response.results.length > 0) {
                            let resultText = `**Found ${response.results.length} results:**\n\n`;
                            response.results.forEach((result, i) => {
                                const preview = result.text.length > 200 ? result.text.substring(0, 200) + '...' : result.text;
                                resultText += `**Result ${i + 1}** (score: ${result.score.toFixed(3)})\n${preview}\n\n`;
                            });
                            onSendMessage('system', resultText);
                        } else {
                            onSendMessage('system', 'No results found.');
                        }
                    } catch (error) {
                        console.error("Search error:", error);
                        onSendMessage('system', 'Failed to search. Please try again.');
                    } finally {
                        setIsLoading(false);
                    }
                    return;

                case '/stats':
                    onSendMessage('user', userMessage);
                    setIsLoading(true);
                    try {
                        const { getStats } = await import('../services/api');
                        const response = await getStats();
                        const kb = response.knowledge_base || {};
                        let statsText = '**System Statistics**\n\n';
                        statsText += `**Knowledge Base:**\n`;
                        statsText += `• Total vectors: ${kb.total_vectors || 0}\n`;
                        statsText += `• Dimension: ${kb.dimension || 0}\n`;
                        statsText += `• Index type: ${kb.index_type || 'N/A'}\n`;
                        onSendMessage('system', statsText);
                    } catch (error) {
                        console.error("Stats error:", error);
                        onSendMessage('system', 'Failed to get stats. Please try again.');
                    } finally {
                        setIsLoading(false);
                    }
                    return;

                case '/tools':
                    onSendMessage('user', userMessage);
                    setIsLoading(true);
                    try {
                        const response = await listTools();
                        if (response.success && response.tools.length > 0) {
                            let toolsText = `**Available MCP Tools (${response.tools.length}):**\n\n`;
                            response.tools.forEach(tool => {
                                const desc = tool.schema?.description || 'No description';
                                const shortDesc = desc.length > 60 ? desc.substring(0, 60) + '...' : desc;
                                toolsText += `• **${tool.name}**: ${shortDesc}\n`;
                            });
                            onSendMessage('system', toolsText);
                        } else {
                            onSendMessage('system', 'No tools available.');
                        }
                    } catch (error) {
                        console.error("Tools error:", error);
                        onSendMessage('system', 'Failed to list tools. Please try again.');
                    } finally {
                        setIsLoading(false);
                    }
                    return;

                case '/read':
                    if (!commandArg) {
                        onSendMessage('user', userMessage);
                        onSendMessage('system', 'Usage: `/read <file_path>` - Read and display file contents');
                        return;
                    }
                    onSendMessage('user', userMessage);
                    setIsLoading(true);
                    try {
                        const response = await readFile(commandArg);
                        if (response.success) {
                            const content = response.content.length > 2000
                                ? response.content.substring(0, 2000) + '\n... [truncated]'
                                : response.content;
                            onSendMessage('system', `**File: ${response.file_path}**\n\n\`\`\`\n${content}\n\`\`\``);
                        }
                    } catch (error) {
                        console.error("Read error:", error);
                        onSendMessage('system', `Failed to read file: ${commandArg}`);
                    } finally {
                        setIsLoading(false);
                    }
                    return;

                case '/list':
                    const dirPath = commandArg || '.';
                    onSendMessage('user', userMessage);
                    setIsLoading(true);
                    try {
                        const response = await listDirectory(dirPath);
                        if (response.success && response.items.length > 0) {
                            let listText = `**Directory: ${response.directory_path}** (${response.items.length} items)\n\n`;
                            response.items.sort((a, b) => {
                                if (a.is_dir && !b.is_dir) return -1;
                                if (!a.is_dir && b.is_dir) return 1;
                                return a.name.localeCompare(b.name);
                            }).forEach(item => {
                                if (item.is_dir) {
                                    listText += `📁 **${item.name}/**\n`;
                                } else {
                                    const size = item.size ? ` (${item.size.toLocaleString()} bytes)` : '';
                                    listText += `📄 ${item.name}${size}\n`;
                                }
                            });
                            onSendMessage('system', listText);
                        } else {
                            onSendMessage('system', 'Directory is empty.');
                        }
                    } catch (error) {
                        console.error("List error:", error);
                        onSendMessage('system', `Failed to list directory: ${dirPath}`);
                    } finally {
                        setIsLoading(false);
                    }
                    return;

                default:
                    onSendMessage('user', userMessage);
                    onSendMessage('system', `Unknown command: \`${command}\`. Type \`/help\` for available commands.`);
                    return;
            }
        }

        // Process attached files first
        setIsLoading(true);
        let fileContext = '';

        if (attachedFiles.length > 0) {
            onSendMessage('system', `Processing ${attachedFiles.length} file(s)...`);
            fileContext = await processFiles(userMessage);
        }

        // Build the full message with file context
        const fullMessage = userMessage + (fileContext ? `\n\n---\n**Attached Files:**${fileContext}` : '');

        // Normal message - use streaming
        onSendMessage('user', userMessage + (attachedFiles.length > 0 ? ` (+ ${attachedFiles.length} file${attachedFiles.length > 1 ? 's' : ''})` : ''));

        let messageStarted = false;

        try {
            await sendMessageStream(
                fullMessage,
                { showThoughts, history: buildHistory() },
                {
                    onToken: (accumulatedContent) => {
                        if (!messageStarted) {
                            // Add assistant message on first token
                            onSendMessage('assistant', accumulatedContent);
                            messageStarted = true;
                        } else {
                            // Update existing message
                            onUpdateMessage?.(accumulatedContent);
                        }
                    },
                    onInfo: (model, modelSize) => {
                        console.log(`Model info received: ${model}, size: ${modelSize}`);
                        if (onModelDetected) {
                            onModelDetected(model, modelSize);
                        }
                    },
                    onDone: (model, modelSize) => {
                        console.log(`Streaming complete, model: ${model}`);
                        if (onModelDetected) {
                            onModelDetected(model, modelSize);
                        }
                    },
                    onError: (error) => {
                        console.error("Streaming error:", error);
                        if (!messageStarted) {
                            onSendMessage('assistant', 'Sorry, I encountered an error. Please try again.');
                        } else {
                            onUpdateMessage?.('Sorry, I encountered an error. Please try again.');
                        }
                    }
                }
            );
        } catch (error) {
            console.error("Failed to send message", error);
            if (!messageStarted) {
                onSendMessage('assistant', 'Sorry, I encountered an error. Please try again.');
            }
        } finally {
            setIsLoading(false);
        }
    };

    const handleKeyDown = (e: React.KeyboardEvent) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSubmit();
        }
    };

    return (
        <div
            className="p-8"
            style={{
                background: `linear-gradient(to top, var(--bg-primary), var(--bg-primary), transparent)`
            }}
        >
            {/* File previews */}
            {attachedFiles.length > 0 && (
                <div className="max-w-3xl mx-auto mb-3">
                    <div className="flex flex-wrap gap-2">
                        {attachedFiles.map((attached, idx) => (
                            <div
                                key={idx}
                                className="relative group rounded-lg overflow-hidden"
                                style={{
                                    backgroundColor: 'var(--bg-tertiary)',
                                    border: '1px solid var(--border-color)',
                                }}
                            >
                                {attached.type === 'image' && attached.preview ? (
                                    <img
                                        src={attached.preview}
                                        alt={attached.file.name}
                                        className="h-16 w-16 object-cover"
                                    />
                                ) : (
                                    <div className="h-16 w-16 flex items-center justify-center">
                                        <span className="text-2xl">📄</span>
                                    </div>
                                )}
                                <button
                                    onClick={() => removeFile(idx)}
                                    className="absolute -top-1 -right-1 w-5 h-5 rounded-full flex items-center justify-center text-xs opacity-0 group-hover:opacity-100 transition-opacity"
                                    style={{
                                        backgroundColor: 'var(--error-color, #ef4444)',
                                        color: 'white'
                                    }}
                                >
                                    ×
                                </button>
                                <div
                                    className="absolute bottom-0 left-0 right-0 text-[8px] truncate px-1 py-0.5"
                                    style={{
                                        backgroundColor: 'rgba(0,0,0,0.6)',
                                        color: 'white'
                                    }}
                                >
                                    {attached.file.name}
                                </div>
                            </div>
                        ))}
                    </div>
                </div>
            )}

            <div className="max-w-3xl mx-auto relative group">
                {/* Hidden file input */}
                <input
                    ref={fileInputRef}
                    type="file"
                    multiple
                    accept="image/*,.pdf,.txt,.md,.doc,.docx"
                    className="hidden"
                    onChange={handleFileSelect}
                />

                {/* Hidden canvas for photo capture */}
                <canvas ref={canvasRef} className="hidden" />

                {/* + Button with Dropdown Menu */}
                <div ref={menuRef} className="absolute left-3 top-1/2 transform -translate-y-1/2">
                    <button
                        onClick={() => setShowAttachMenu(!showAttachMenu)}
                        disabled={isLoading || isUploading}
                        className="w-8 h-8 rounded-full flex items-center justify-center transition-all hover:scale-110 disabled:opacity-50"
                        style={{
                            backgroundColor: 'var(--accent-color, #3b82f6)',
                            color: 'white'
                        }}
                        title="Attach files or take photo"
                    >
                        <span style={{ marginTop: '-2px', fontSize: '20px', fontWeight: 'bold' }}>+</span>
                    </button>

                    {/* Dropdown Menu */}
                    {showAttachMenu && (
                        <div
                            className="absolute bottom-full left-0 mb-2 rounded-lg shadow-xl overflow-hidden"
                            style={{
                                backgroundColor: 'var(--bg-secondary, #1f2937)',
                                border: '1px solid var(--border-color, #374151)',
                                minWidth: '140px'
                            }}
                        >
                            <button
                                onClick={() => {
                                    fileInputRef.current?.click();
                                    setShowAttachMenu(false);
                                }}
                                className="w-full px-4 py-3 text-left flex items-center gap-3 transition-colors hover:bg-white/10"
                                style={{ color: 'var(--text-primary, #f9fafb)' }}
                            >
                                <span className="text-lg">📄</span>
                                <span className="font-medium">File</span>
                            </button>
                            <button
                                onClick={startCamera}
                                className="w-full px-4 py-3 text-left flex items-center gap-3 transition-colors hover:bg-white/10"
                                style={{
                                    color: 'var(--text-primary, #f9fafb)',
                                    borderTop: '1px solid var(--border-color, #374151)'
                                }}
                            >
                                <span className="text-lg">📷</span>
                                <span className="font-medium">Photo</span>
                            </button>
                        </div>
                    )}
                </div>

                <input
                    type="text"
                    placeholder={attachedFiles.length > 0 ? "Add a message about your files..." : "Ask Symboliq... (try /help or + to attach)"}
                    className="w-full rounded-xl py-4 pl-14 pr-12 focus:outline-none transition-all font-light shadow-2xl disabled:opacity-50"
                    style={{
                        backgroundColor: 'var(--bg-tertiary)',
                        border: '1px solid var(--border-color)',
                        color: 'var(--text-primary)',
                    }}
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={handleKeyDown}
                    disabled={isLoading || isUploading}
                />
                <div
                    className="absolute right-4 top-1/2 transform -translate-y-1/2 flex items-center gap-2"
                    style={{ color: 'var(--text-muted)' }}
                >
                    {isUploading ? (
                        <span className="text-xs animate-pulse">Processing...</span>
                    ) : (
                        <span
                            className="text-xs px-1.5 py-0.5 rounded font-mono"
                            style={{ border: '1px solid var(--border-color)' }}
                        >⏎</span>
                    )}
                </div>
            </div>

            {/* Camera Modal */}
            {showCameraModal && (
                <div
                    className="fixed inset-0 z-50 flex items-center justify-center"
                    style={{ backgroundColor: 'rgba(0, 0, 0, 0.85)' }}
                >
                    <div
                        className="relative rounded-2xl overflow-hidden shadow-2xl"
                        style={{
                            backgroundColor: 'var(--bg-secondary, #1f2937)',
                            maxWidth: '90vw',
                            maxHeight: '90vh'
                        }}
                    >
                        {/* Header */}
                        <div
                            className="px-6 py-4 flex items-center justify-between"
                            style={{ borderBottom: '1px solid var(--border-color, #374151)' }}
                        >
                            <h3
                                className="text-lg font-semibold"
                                style={{ color: 'var(--text-primary, #f9fafb)' }}
                            >
                                📷 Take Photo
                            </h3>
                            <button
                                onClick={closeCameraModal}
                                className="w-8 h-8 rounded-full flex items-center justify-center transition-colors hover:bg-white/10"
                                style={{ color: 'var(--text-muted, #9ca3af)' }}
                            >
                                ✕
                            </button>
                        </div>

                        {/* Video Preview */}
                        <div className="p-4">
                            <video
                                ref={videoRef}
                                autoPlay
                                playsInline
                                muted
                                className="rounded-lg"
                                style={{
                                    maxWidth: '100%',
                                    maxHeight: '60vh',
                                    backgroundColor: '#000'
                                }}
                            />
                        </div>

                        {/* Capture Button */}
                        <div
                            className="px-6 py-4 flex justify-center"
                            style={{ borderTop: '1px solid var(--border-color, #374151)' }}
                        >
                            <button
                                onClick={capturePhoto}
                                className="px-8 py-3 rounded-full font-semibold transition-all hover:scale-105 active:scale-95"
                                style={{
                                    backgroundColor: 'var(--accent-color, #3b82f6)',
                                    color: 'white'
                                }}
                            >
                                📸 Capture Photo
                            </button>
                        </div>
                    </div>
                </div>
            )}

            <div className="text-center mt-4">
                <p
                    className="text-[10px] font-mono tracking-widest uppercase"
                    style={{ color: 'var(--text-muted)' }}
                >
                    Running Locally • No Data Leaves This Device
                </p>
            </div>
        </div>
    );
};

export default ChatInput;

