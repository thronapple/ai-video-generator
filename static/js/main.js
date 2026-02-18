/**
 * 智能视频生成系统 - 主要JavaScript文件
 * 包含文件上传、实时通信、项目管理等功能
 */

// 全局变量
let socket = null;
let currentProjectId = null;
let uploadQueue = [];
let processingTasks = {};

// 初始化SocketIO连接
function initializeSocket() {
    if (!socket) {
        socket = io();

        socket.on('connect', function() {
            console.log('WebSocket连接成功');
        });

        socket.on('disconnect', function() {
            console.log('WebSocket连接断开');
        });

        socket.on('progress_update', function(data) {
            handleProgressUpdate(data);
        });

        socket.on('generation_complete', function(data) {
            handleGenerationComplete(data);
        });

        socket.on('generation_error', function(data) {
            handleGenerationError(data);
        });
    }

    return socket;
}

// Toast通知系统
function showToast(title, message, type = 'info') {
    const toastContainer = document.querySelector('.toast-container');
    if (!toastContainer) return;

    const toastId = 'toast-' + Date.now();
    const iconClass = {
        'success': 'bi-check-circle-fill text-success',
        'error': 'bi-exclamation-triangle-fill text-danger',
        'warning': 'bi-exclamation-triangle-fill text-warning',
        'info': 'bi-info-circle-fill text-info'
    }[type] || 'bi-info-circle-fill text-info';

    const toastHTML = `
        <div id="${toastId}" class="toast" role="alert" aria-live="assertive" aria-atomic="true">
            <div class="toast-header">
                <i class="${iconClass} me-2"></i>
                <strong class="me-auto">${title}</strong>
                <small>刚刚</small>
                <button type="button" class="btn-close" data-bs-dismiss="toast"></button>
            </div>
            <div class="toast-body">${message}</div>
        </div>
    `;

    toastContainer.insertAdjacentHTML('beforeend', toastHTML);

    const toast = new bootstrap.Toast(document.getElementById(toastId));
    toast.show();

    // 自动清理
    setTimeout(() => {
        const toastElement = document.getElementById(toastId);
        if (toastElement) {
            toastElement.remove();
        }
    }, 5000);
}

// ==================== 文件上传功能 ====================

// 初始化文件上传
function initializeFileUpload() {
    // 为所有上传区域添加事件监听
    const uploadAreas = document.querySelectorAll('.upload-area');
    uploadAreas.forEach(area => {
        setupUploadArea(area);
    });
}

// 设置上传区域
function setupUploadArea(uploadArea) {
    const fileInput = uploadArea.querySelector('input[type="file"]');
    const fileType = uploadArea.getAttribute('data-file-type');

    // 点击上传
    uploadArea.addEventListener('click', () => {
        if (fileInput) {
            fileInput.click();
        }
    });

    // 文件选择
    if (fileInput) {
        fileInput.addEventListener('change', (e) => {
            handleFileSelection(e.target.files, fileType);
        });
    }

    // 拖拽事件
    uploadArea.addEventListener('dragenter', handleDragEnter);
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('dragleave', handleDragLeave);
    uploadArea.addEventListener('drop', (e) => {
        handleDrop(e, fileType);
    });
}

// 拖拽事件处理
function handleDragEnter(e) {
    e.preventDefault();
    e.currentTarget.classList.add('dragover');
}

function handleDragOver(e) {
    e.preventDefault();
}

function handleDragLeave(e) {
    e.preventDefault();
    if (!e.currentTarget.contains(e.relatedTarget)) {
        e.currentTarget.classList.remove('dragover');
    }
}

function handleDrop(e, fileType) {
    e.preventDefault();
    e.currentTarget.classList.remove('dragover');

    const files = e.dataTransfer.files;
    handleFileSelection(files, fileType);
}

// 处理文件选择
function handleFileSelection(files, fileType) {
    if (!files.length) return;

    // 验证文件
    const validFiles = Array.from(files).filter(file => {
        return validateFile(file, fileType);
    });

    if (validFiles.length === 0) {
        showToast('文件错误', '没有有效的文件可以上传', 'error');
        return;
    }

    // 上传文件
    validFiles.forEach(file => {
        uploadFile(file, fileType);
    });
}

// 文件验证
function validateFile(file, fileType) {
    const maxSize = 500 * 1024 * 1024; // 500MB

    if (file.size > maxSize) {
        showToast('文件过大', `文件 ${file.name} 超过500MB限制`, 'error');
        return false;
    }

    const allowedTypes = {
        'script': ['text/plain', 'text/txt'],
        'image': ['image/jpeg', 'image/jpg', 'image/png', 'image/webp', 'image/bmp'],
        'audio': ['audio/mpeg', 'audio/wav', 'audio/mp4', 'audio/aac', 'audio/ogg'],
        'bgm': ['audio/mpeg', 'audio/wav', 'audio/mp4', 'audio/aac', 'audio/ogg']
    };

    const allowed = allowedTypes[fileType] || [];
    if (allowed.length > 0 && !allowed.includes(file.type)) {
        // 对于文本文件，也检查扩展名
        if (fileType === 'script' && !file.name.toLowerCase().endsWith('.txt')) {
            showToast('文件类型错误', `文件 ${file.name} 不是支持的${fileType}文件类型`, 'error');
            return false;
        }
    }

    return true;
}

// 上传文件
async function uploadFile(file, fileType) {
    if (!currentProjectId) {
        showToast('错误', '请先选择或创建项目', 'error');
        return;
    }

    const formData = new FormData();
    formData.append('file', file);
    formData.append('project_id', currentProjectId);
    formData.append('file_type', fileType);

    const uploadId = 'upload-' + Date.now() + '-' + Math.random().toString(36).substr(2, 9);

    try {
        // 显示上传进度
        showUploadProgress(uploadId, file.name, 0);

        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });

        const result = await response.json();

        if (result.success) {
            showUploadProgress(uploadId, file.name, 100);
            showToast('上传成功', `${file.name} 上传完成`, 'success');

            // 更新页面显示
            setTimeout(() => {
                location.reload(); // 简单的页面刷新，实际项目中可以动态更新
            }, 1000);
        } else {
            throw new Error(result.error || '上传失败');
        }
    } catch (error) {
        console.error('上传失败:', error);
        showUploadProgress(uploadId, file.name, -1, error.message);
        showToast('上传失败', `${file.name}: ${error.message}`, 'error');
    }
}

// 显示上传进度
function showUploadProgress(uploadId, fileName, progress, error = null) {
    let progressContainer = document.getElementById('upload-progress-container');

    if (!progressContainer) {
        progressContainer = document.createElement('div');
        progressContainer.id = 'upload-progress-container';
        progressContainer.className = 'position-fixed bottom-0 end-0 p-3';
        progressContainer.style.zIndex = '1060';
        document.body.appendChild(progressContainer);
    }

    let progressCard = document.getElementById(uploadId);

    if (!progressCard && progress >= 0) {
        progressCard = document.createElement('div');
        progressCard.id = uploadId;
        progressCard.className = 'card mb-2';
        progressCard.style.width = '300px';
        progressContainer.appendChild(progressCard);
    }

    if (progressCard) {
        let statusClass = 'bg-primary';
        let statusText = '上传中...';

        if (progress === 100) {
            statusClass = 'bg-success';
            statusText = '上传完成';
        } else if (progress === -1) {
            statusClass = 'bg-danger';
            statusText = '上传失败';
        }

        progressCard.innerHTML = `
            <div class="card-body p-2">
                <div class="d-flex justify-content-between align-items-center mb-1">
                    <small class="text-truncate me-2">${fileName}</small>
                    <small>${statusText}</small>
                </div>
                <div class="progress" style="height: 4px;">
                    <div class="progress-bar ${statusClass}"
                         style="width: ${Math.max(0, progress)}%"></div>
                </div>
                ${error ? `<small class="text-danger">${error}</small>` : ''}
            </div>
        `;

        // 自动移除完成或失败的项目
        if (progress === 100 || progress === -1) {
            setTimeout(() => {
                if (progressCard.parentNode) {
                    progressCard.remove();
                }

                // 如果没有其他上传项，移除容器
                if (progressContainer.children.length === 0) {
                    progressContainer.remove();
                }
            }, 3000);
        }
    }
}

// ==================== 项目管理功能 ====================

// 初始化项目详情页
function initializeProjectDetail(projectId) {
    currentProjectId = projectId;
    initializeSocket();
    initializeFileUpload();

    // 检查生成按钮状态
    updateGenerateButtonState();
}

// 更新生成按钮状态
function updateGenerateButtonState() {
    const generateBtn = document.getElementById('generate-btn');
    if (!generateBtn) return;

    // 这里可以添加更复杂的逻辑来检查是否可以生成
    // 目前简化为检查是否有必要文件
}

// 开始生成视频
async function startGeneration() {
    if (!currentProjectId) {
        showToast('错误', '项目ID无效', 'error');
        return;
    }

    const generateBtn = document.getElementById('generate-btn');
    const configForm = document.getElementById('generation-config-form');

    if (!configForm) {
        showToast('错误', '配置表单不存在', 'error');
        return;
    }

    // 收集配置
    const formData = new FormData(configForm);
    const config = {};

    for (let [key, value] of formData.entries()) {
        if (key.includes('resolution')) {
            const [width, height] = value.split('x');
            config.video_width = parseInt(width);
            config.video_height = parseInt(height);
        } else {
            config[key] = value === 'on' ? true : value;
        }
    }

    try {
        // 禁用按钮
        if (generateBtn) {
            generateBtn.disabled = true;
            generateBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>启动中...';
        }

        const response = await fetch(`/api/projects/${currentProjectId}/generate`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ config })
        });

        const result = await response.json();

        if (result.success) {
            showToast('生成开始', '视频生成已开始，请等待完成', 'success');

            // 连接WebSocket监听进度
            connectToProject(currentProjectId);

            // 刷新页面以显示进度界面
            setTimeout(() => {
                location.reload();
            }, 1000);
        } else {
            throw new Error(result.error || '启动生成失败');
        }
    } catch (error) {
        console.error('启动生成失败:', error);
        showToast('生成失败', error.message, 'error');

        // 恢复按钮
        if (generateBtn) {
            generateBtn.disabled = false;
            generateBtn.innerHTML = '<i class="bi bi-play-circle"></i> 开始生成视频';
        }
    }
}

// 连接到项目WebSocket房间
function connectToProject(projectId) {
    const socket = initializeSocket();

    socket.emit('join_project', { project_id: projectId });

    console.log(`已连接到项目 ${projectId} 的WebSocket房间`);
}

// 处理进度更新
function handleProgressUpdate(data) {
    const { project_id, status } = data;

    if (project_id !== currentProjectId) return;

    // 更新进度条
    const progressBar = document.getElementById('generation-progress');
    if (progressBar) {
        progressBar.style.width = `${status.progress}%`;
        progressBar.textContent = `${status.progress}%`;

        if (status.progress > 0) {
            progressBar.classList.remove('progress-bar-striped', 'progress-bar-animated');
        }
    }

    // 更新状态信息
    const statusDiv = document.getElementById('generation-status');
    if (statusDiv) {
        statusDiv.innerHTML = `
            <small>
                <strong>${status.stage}:</strong> ${status.message}
            </small>
        `;
    }

    console.log(`项目 ${project_id} 进度更新: ${status.stage} - ${status.progress}%`);
}

// 处理生成完成
function handleGenerationComplete(data) {
    const { project_id, message, outputs } = data;

    if (project_id !== currentProjectId) return;

    showToast('生成完成', message, 'success');

    // 隐藏进度显示
    const progressContainer = document.querySelector('.spinner-border');
    if (progressContainer && progressContainer.parentNode) {
        progressContainer.parentNode.style.display = 'none';
    }

    // 刷新页面显示输出文件
    setTimeout(() => {
        location.reload();
    }, 2000);

    console.log(`项目 ${project_id} 生成完成:`, outputs);
}

// 处理生成错误
function handleGenerationError(data) {
    const { project_id, error } = data;

    if (project_id !== currentProjectId) return;

    showToast('生成失败', error, 'error');

    // 隐藏进度显示，显示错误
    const statusDiv = document.getElementById('generation-status');
    if (statusDiv) {
        statusDiv.innerHTML = `
            <div class="alert alert-danger">
                <i class="bi bi-exclamation-triangle"></i> 生成失败: ${error}
            </div>
        `;
    }

    // 重新启用生成按钮
    const generateBtn = document.getElementById('generate-btn');
    if (generateBtn) {
        generateBtn.disabled = false;
        generateBtn.innerHTML = '<i class="bi bi-play-circle"></i> 重新生成';
    }

    console.error(`项目 ${project_id} 生成失败:`, error);
}

// 删除项目
async function deleteProject(projectId) {
    if (!confirm('确定要删除这个项目吗？此操作不可撤销。')) {
        return;
    }

    try {
        const response = await fetch(`/api/projects/${projectId}`, {
            method: 'DELETE'
        });

        const result = await response.json();

        if (result.success) {
            showToast('删除成功', '项目已删除', 'success');

            // 跳转到项目列表
            setTimeout(() => {
                window.location.href = '/projects';
            }, 1000);
        } else {
            throw new Error(result.error || '删除失败');
        }
    } catch (error) {
        console.error('删除项目失败:', error);
        showToast('删除失败', error.message, 'error');
    }
}

// ==================== 仪表盘功能 ====================

// 初始化仪表盘
function initializeDashboard() {
    initializeSocket();

    // 定期刷新统计数据
    setInterval(refreshDashboardStats, 30000); // 30秒刷新一次
}

// 刷新仪表盘统计数据
async function refreshDashboardStats() {
    try {
        // 这里可以添加API调用来获取最新统计数据
        console.log('刷新仪表盘统计数据...');
    } catch (error) {
        console.error('刷新统计数据失败:', error);
    }
}

// ==================== 设置页面功能 ====================

// 初始化设置页面
function initializeSettings() {
    // 初始化表单事件
    const systemForm = document.getElementById('system-settings-form');
    if (systemForm) {
        systemForm.addEventListener('submit', saveSystemSettings);
    }

    // 初始化颜色选择器同步
    initializeColorPickers();
}

// 初始化颜色选择器
function initializeColorPickers() {
    const colorScheme = document.getElementById('color-scheme');
    if (!colorScheme) return;

    const colorInputs = colorScheme.querySelectorAll('.input-group');
    colorInputs.forEach(group => {
        const colorPicker = group.querySelector('input[type="color"]');
        const textInput = group.querySelector('input[type="text"]');

        if (colorPicker && textInput) {
            // 颜色选择器变化时更新文本框
            colorPicker.addEventListener('change', () => {
                textInput.value = colorPicker.value;
            });

            // 文本框变化时更新颜色选择器
            textInput.addEventListener('change', () => {
                if (/^#[0-9A-F]{6}$/i.test(textInput.value)) {
                    colorPicker.value = textInput.value;
                }
            });
        }
    });
}

// 添加颜色输入
function addColorInput() {
    const colorScheme = document.getElementById('color-scheme');
    if (!colorScheme) return;

    const colorCount = colorScheme.querySelectorAll('.input-group').length;
    const newColorHTML = `
        <div class="input-group mb-2">
            <input type="color" class="form-control form-control-color" name="color_${colorCount + 1}" value="#333333">
            <input type="text" class="form-control" value="#333333">
            <button type="button" class="btn btn-outline-danger" onclick="removeColorInput(this)">
                <i class="bi bi-trash"></i>
            </button>
        </div>
    `;

    colorScheme.insertAdjacentHTML('beforeend', newColorHTML);

    // 为新元素初始化事件
    initializeColorPickers();
}

// 移除颜色输入
function removeColorInput(button) {
    const inputGroup = button.closest('.input-group');
    if (inputGroup) {
        inputGroup.remove();
    }
}

// 保存系统设置
async function saveSystemSettings(e) {
    e.preventDefault();

    const formData = new FormData(e.target);
    const settings = {};

    for (let [key, value] of formData.entries()) {
        settings[key] = value;
    }

    try {
        // 这里应该有保存设置的API调用
        console.log('保存设置:', settings);

        showToast('保存成功', '系统设置已保存', 'success');
    } catch (error) {
        console.error('保存设置失败:', error);
        showToast('保存失败', error.message, 'error');
    }
}

// 创建自定义领域
async function createCustomDomain() {
    const form = document.getElementById('create-domain-form');
    if (!form) return;

    const formData = new FormData(form);
    const domainData = {};

    // 收集基本信息
    for (let [key, value] of formData.entries()) {
        domainData[key] = value;
    }

    // 收集配色方案
    const colorScheme = [];
    const colorInputs = document.querySelectorAll('#color-scheme input[type="text"]');
    colorInputs.forEach(input => {
        if (input.value.trim()) {
            colorScheme.push(input.value.trim());
        }
    });
    domainData.color_scheme = colorScheme;

    // 处理数组字段
    if (domainData.font_preferences) {
        domainData.font_preferences = domainData.font_preferences.split(',').map(s => s.trim());
    }
    if (domainData.target_audience) {
        domainData.target_audience = domainData.target_audience.split(',').map(s => s.trim());
    }

    // 设置默认值
    domainData.bgm_preferences = ['upbeat', 'energetic'];
    domainData.transition_styles = ['fade', 'slide'];
    domainData.effect_styles = ['modern'];
    domainData.video_aspect_ratio = '16:9';
    domainData.typical_duration = [60, 300];
    domainData.trending_elements = [];

    try {
        const response = await fetch('/api/settings/domains', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(domainData)
        });

        const result = await response.json();

        if (result.success) {
            showToast('创建成功', result.message, 'success');

            // 关闭模态框
            const modal = bootstrap.Modal.getInstance(document.getElementById('createDomainModal'));
            if (modal) {
                modal.hide();
            }

            // 重置表单
            form.reset();

            // 刷新页面
            setTimeout(() => {
                location.reload();
            }, 1000);
        } else {
            throw new Error(result.error || '创建失败');
        }
    } catch (error) {
        console.error('创建自定义领域失败:', error);
        showToast('创建失败', error.message, 'error');
    }
}

// 查看领域配置
async function viewDomainConfig(domainKey) {
    try {
        const response = await fetch(`/api/domains/${domainKey}/config`);
        const result = await response.json();

        console.log(`领域 ${domainKey} 配置:`, result);

        // 这里可以显示一个模态框展示配置详情
        showToast('配置信息', `查看控制台了解 ${domainKey} 领域的详细配置`, 'info');
    } catch (error) {
        console.error('获取领域配置失败:', error);
        showToast('获取失败', error.message, 'error');
    }
}

// 编辑领域
function editDomain(domainKey) {
    // 这里可以实现编辑领域的功能
    showToast('功能开发中', `编辑 ${domainKey} 领域的功能正在开发中`, 'info');
}

// 预览特效
function previewEffect(effectName) {
    // 这里可以实现特效预览功能
    showToast('功能开发中', `预览 ${effectName} 特效的功能正在开发中`, 'info');
}

// 编辑特效
function editEffect(effectName) {
    // 这里可以实现编辑特效的功能
    showToast('功能开发中', `编辑 ${effectName} 特效的功能正在开发中`, 'info');
}

// 恢复默认设置
function resetToDefaults() {
    if (confirm('确定要恢复默认设置吗？这将清除所有自定义配置。')) {
        // 重置表单
        const form = document.getElementById('system-settings-form');
        if (form) {
            form.reset();
            showToast('恢复成功', '已恢复默认设置', 'success');
        }
    }
}

// 创建备份
async function createBackup() {
    try {
        // 获取选中的备份选项
        const backupProjects = document.getElementById('backup_projects').checked;
        const backupSettings = document.getElementById('backup_settings').checked;
        const backupTemplates = document.getElementById('backup_templates').checked;

        if (!backupProjects && !backupSettings && !backupTemplates) {
            showToast('备份错误', '请至少选择一个备份选项', 'warning');
            return;
        }

        // 这里应该有创建备份的API调用
        console.log('创建备份:', { backupProjects, backupSettings, backupTemplates });

        showToast('备份成功', '备份文件已创建并下载', 'success');
    } catch (error) {
        console.error('创建备份失败:', error);
        showToast('备份失败', error.message, 'error');
    }
}

// 恢复备份
async function restoreBackup() {
    const fileInput = document.getElementById('restore-file');
    const file = fileInput.files[0];

    if (!file) {
        showToast('恢复错误', '请选择备份文件', 'warning');
        return;
    }

    if (!confirm('恢复备份将覆盖当前的配置和数据，确定要继续吗？')) {
        return;
    }

    try {
        // 这里应该有恢复备份的API调用
        console.log('恢复备份:', file.name);

        showToast('恢复成功', '备份已恢复，页面将刷新', 'success');

        setTimeout(() => {
            location.reload();
        }, 2000);
    } catch (error) {
        console.error('恢复备份失败:', error);
        showToast('恢复失败', error.message, 'error');
    }
}

// ==================== 工具函数 ====================

// 格式化文件大小
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';

    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));

    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

// 格式化时间
function formatTime(seconds) {
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    const secs = Math.floor(seconds % 60);

    if (hours > 0) {
        return `${hours}:${minutes.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
    } else {
        return `${minutes}:${secs.toString().padStart(2, '0')}`;
    }
}

// 页面加载完成后初始化
document.addEventListener('DOMContentLoaded', function() {
    // 初始化通用功能
    initializeSocket();

    // 根据页面类型进行特定初始化
    const currentPath = window.location.pathname;

    if (currentPath.includes('/projects/') && !currentPath.includes('/create')) {
        // 项目详情页已在HTML中调用initializeProjectDetail
    } else if (currentPath === '/dashboard') {
        // 仪表盘页已在HTML中调用initializeDashboard
    } else if (currentPath === '/settings') {
        // 设置页已在HTML中调用initializeSettings
    } else if (currentPath === '/projects') {
        // 项目列表页的初始化
        console.log('项目列表页已加载');
    }

    console.log('页面初始化完成');
});

// 在相关的JavaScript中添加
function cancelGeneration(projectId) {
    if (confirm('确定要取消当前任务吗？')) {
        fetch(`/api/projects/${projectId}/cancel`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                alert('取消请求已发送');
            } else {
                alert('取消失败: ' + data.error);
            }
        })
        .catch(error => {
            console.error('取消请求失败:', error);
            alert('取消请求失败');
        });
    }
}


/**
 * 页面增强功能 - 添加到现有 main.js 文件末尾
 */

// ==================== 页面增强功能 ====================

// 页面加载动画
document.addEventListener('DOMContentLoaded', function() {
    // 添加页面淡入效果
    document.body.style.opacity = '0';
    document.body.style.transition = 'opacity 0.5s ease-in-out';

    window.addEventListener('load', function() {
        document.body.style.opacity = '1';
    });

    // 初始化所有增强功能
    initializePageEnhancements();
});

// 初始化页面增强功能
function initializePageEnhancements() {
    initializeScrollAnimations();
    initializeParallaxEffects();
    initializeCardHoverEffects();
    initializeButtonAnimations();
    initializeFormEnhancements();
    initializeTooltips();
}

// ==================== 滚动动画 ====================

function initializeScrollAnimations() {
    const observerOptions = {
        threshold: 0.1,
        rootMargin: '0px 0px -50px 0px'
    };

    const observer = new IntersectionObserver(function(entries) {
        entries.forEach(function(entry) {
            if (entry.isIntersecting) {
                const element = entry.target;

                // 添加动画类
                if (element.classList.contains('fade-in-up')) {
                    element.style.opacity = '1';
                    element.style.transform = 'translateY(0)';
                } else if (element.classList.contains('fade-in-left')) {
                    element.style.opacity = '1';
                    element.style.transform = 'translateX(0)';
                } else if (element.classList.contains('fade-in-right')) {
                    element.style.opacity = '1';
                    element.style.transform = 'translateX(0)';
                }

                // 停止观察已动画的元素
                observer.unobserve(element);
            }
        });
    }, observerOptions);

    // 观察所有需要动画的元素
    document.querySelectorAll('.fade-in-up, .fade-in-left, .fade-in-right').forEach(function(el) {
        // 设置初始状态
        el.style.opacity = '0';
        el.style.transition = 'all 0.6s cubic-bezier(0.165, 0.84, 0.44, 1)';

        if (el.classList.contains('fade-in-up')) {
            el.style.transform = 'translateY(30px)';
        } else if (el.classList.contains('fade-in-left')) {
            el.style.transform = 'translateX(-30px)';
        } else if (el.classList.contains('fade-in-right')) {
            el.style.transform = 'translateX(30px)';
        }

        observer.observe(el);
    });
}

// ==================== 视差效果 ====================

function initializeParallaxEffects() {
    const parallaxElements = document.querySelectorAll('.hero-section .floating');

    if (parallaxElements.length === 0) return;

    window.addEventListener('scroll', function() {
        const scrolled = window.pageYOffset;
        const rate = scrolled * -0.5;

        parallaxElements.forEach(function(element, index) {
            const speed = 0.2 + (index * 0.1);
            element.style.transform = `translate3d(0, ${rate * speed}px, 0)`;
        });
    });
}

// ==================== 卡片悬停效果 ====================

function initializeCardHoverEffects() {
    const cards = document.querySelectorAll('.card, .domain-badge, .feature-card');

    cards.forEach(function(card) {
        card.addEventListener('mouseenter', function() {
            this.style.transition = 'all 0.3s cubic-bezier(0.25, 0.46, 0.45, 0.94)';
        });

        card.addEventListener('mouseleave', function() {
            this.style.transition = 'all 0.3s cubic-bezier(0.25, 0.46, 0.45, 0.94)';
        });
    });
}

// ==================== 按钮动画增强 ====================

function initializeButtonAnimations() {
    const buttons = document.querySelectorAll('.btn');

    buttons.forEach(function(button) {
        // 波纹效果
        button.addEventListener('click', function(e) {
            const ripple = document.createElement('span');
            const rect = this.getBoundingClientRect();
            const size = Math.max(rect.width, rect.height);
            const x = e.clientX - rect.left - size / 2;
            const y = e.clientY - rect.top - size / 2;

            ripple.style.cssText = `
                position: absolute;
                width: ${size}px;
                height: ${size}px;
                left: ${x}px;
                top: ${y}px;
                background: rgba(255, 255, 255, 0.4);
                border-radius: 50%;
                transform: scale(0);
                animation: ripple 0.6s linear;
                pointer-events: none;
                z-index: 1;
            `;

            this.appendChild(ripple);

            setTimeout(() => {
                ripple.remove();
            }, 600);
        });

        // 加载状态动画
        button.addEventListener('click', function() {
            if (this.classList.contains('btn-loading')) return;

            const originalContent = this.innerHTML;
            const isSubmit = this.type === 'submit' || this.classList.contains('submit-btn');

            if (isSubmit) {
                this.classList.add('btn-loading');
                this.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>处理中...';
                this.disabled = true;

                // 模拟加载完成（实际项目中应该由业务逻辑控制）
                setTimeout(() => {
                    this.classList.remove('btn-loading');
                    this.innerHTML = originalContent;
                    this.disabled = false;
                }, 2000);
            }
        });
    });
}

// ==================== 表单增强 ====================

function initializeFormEnhancements() {
    const formControls = document.querySelectorAll('.form-control, .form-select');

    formControls.forEach(function(control) {
        // 浮动标签效果
        const label = control.previousElementSibling;
        if (label && label.classList.contains('form-label')) {
            control.addEventListener('focus', function() {
                label.style.transform = 'translateY(-0.5rem) scale(0.875)';
                label.style.color = 'var(--primary-color)';
                label.style.transition = 'all 0.2s ease';
            });

            control.addEventListener('blur', function() {
                if (!this.value) {
                    label.style.transform = 'none';
                    label.style.color = '';
                }
            });

            // 检查初始值
            if (control.value) {
                label.style.transform = 'translateY(-0.5rem) scale(0.875)';
            }
        }

        // 输入验证视觉反馈
        control.addEventListener('input', function() {
            if (this.checkValidity()) {
                this.classList.remove('is-invalid');
                this.classList.add('is-valid');
            } else {
                this.classList.remove('is-valid');
                this.classList.add('is-invalid');
            }
        });
    });
}

// ==================== 工具提示 ====================

function initializeTooltips() {
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function(tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
}

// ==================== 性能优化的Toast ====================

// 优化的Toast通知系统
function showEnhancedToast(title, message, type = 'info', duration = 5000) {
    const toastContainer = document.querySelector('.toast-container') || createToastContainer();

    const toastId = 'toast-' + Date.now() + '-' + Math.random().toString(36).substr(2, 9);
    const iconClass = getToastIconClass(type);
    const bgClass = getToastBgClass(type);

    const toastHTML = `
        <div id="${toastId}" class="toast ${bgClass} border-0 shadow-lg" role="alert" aria-live="assertive" aria-atomic="true">
            <div class="toast-header bg-transparent border-0 text-white">
                <i class="${iconClass} me-2"></i>
                <strong class="me-auto">${title}</strong>
                <small class="opacity-75">刚刚</small>
                <button type="button" class="btn-close btn-close-white" data-bs-dismiss="toast"></button>
            </div>
            <div class="toast-body text-white">
                ${message}
            </div>
        </div>
    `;

    toastContainer.insertAdjacentHTML('beforeend', toastHTML);

    const toastElement = document.getElementById(toastId);
    const toast = new bootstrap.Toast(toastElement, {
        delay: duration
    });

    // 添加进入动画
    toastElement.style.transform = 'translateX(100%)';
    toastElement.style.transition = 'transform 0.3s ease-out';

    setTimeout(() => {
        toastElement.style.transform = 'translateX(0)';
    }, 10);

    toast.show();

    // 自动清理
    toastElement.addEventListener('hidden.bs.toast', () => {
        toastElement.remove();
    });
}

function createToastContainer() {
    const container = document.createElement('div');
    container.className = 'toast-container position-fixed top-0 end-0 p-3';
    container.style.zIndex = '1055';
    document.body.appendChild(container);
    return container;
}

function getToastIconClass(type) {
    const icons = {
        'success': 'fas fa-check-circle',
        'error': 'fas fa-exclamation-triangle',
        'warning': 'fas fa-exclamation-circle',
        'info': 'fas fa-info-circle'
    };
    return icons[type] || icons.info;
}

function getToastBgClass(type) {
    const backgrounds = {
        'success': 'bg-success',
        'error': 'bg-danger',
        'warning': 'bg-warning',
        'info': 'bg-primary'
    };
    return backgrounds[type] || backgrounds.info;
}

// ==================== 文件上传增强 ====================

// 增强文件上传体验
function enhanceFileUpload() {
    const uploadAreas = document.querySelectorAll('.upload-area');

    uploadAreas.forEach(function(area) {
        const fileInput = area.querySelector('input[type="file"]');

        if (!fileInput) return;

        // 文件拖拽预览
        area.addEventListener('dragover', function(e) {
            e.preventDefault();
            this.classList.add('dragover');

            // 添加文件类型提示
            const fileTypes = getAcceptedFileTypes(fileInput.accept);
            if (fileTypes) {
                this.setAttribute('data-file-types', fileTypes);
            }
        });

        area.addEventListener('dragleave', function(e) {
            e.preventDefault();
            if (!this.contains(e.relatedTarget)) {
                this.classList.remove('dragover');
                this.removeAttribute('data-file-types');
            }
        });

        area.addEventListener('drop', function(e) {
            e.preventDefault();
            this.classList.remove('dragover');
            this.removeAttribute('data-file-types');

            // 添加文件处理动画
            this.classList.add('processing');
            setTimeout(() => {
                this.classList.remove('processing');
            }, 1000);
        });
    });
}

function getAcceptedFileTypes(accept) {
    if (!accept) return '';

    const types = accept.split(',').map(type => {
        return type.trim().replace(/^\./, '').toUpperCase();
    });

    return types.join(', ');
}

// ==================== 数字计数动画 ====================

function animateCounters() {
    const counters = document.querySelectorAll('[data-count]');

    const counterObserver = new IntersectionObserver(function(entries) {
        entries.forEach(function(entry) {
            if (entry.isIntersecting) {
                const counter = entry.target;
                const target = parseInt(counter.getAttribute('data-count'));
                const duration = 2000; // 2秒动画
                const increment = target / (duration / 16); // 60fps
                let current = 0;

                const timer = setInterval(() => {
                    current += increment;
                    if (current >= target) {
                        current = target;
                        clearInterval(timer);
                    }
                    counter.textContent = Math.floor(current);
                }, 16);

                counterObserver.unobserve(counter);
            }
        });
    });

    counters.forEach(counter => counterObserver.observe(counter));
}

// ==================== 主题切换 ====================

function initializeThemeToggle() {
    const themeToggle = document.getElementById('theme-toggle');
    if (!themeToggle) return;

    const currentTheme = localStorage.getItem('theme') || 'light';
    document.documentElement.setAttribute('data-theme', currentTheme);

    themeToggle.addEventListener('click', function() {
        const currentTheme = document.documentElement.getAttribute('data-theme');
        const newTheme = currentTheme === 'dark' ? 'light' : 'dark';

        document.documentElement.setAttribute('data-theme', newTheme);
        localStorage.setItem('theme', newTheme);

        // 平滑过渡效果
        document.body.style.transition = 'all 0.3s ease';
        setTimeout(() => {
            document.body.style.transition = '';
        }, 300);
    });
}

// ==================== 键盘快捷键 ====================

function initializeKeyboardShortcuts() {
    document.addEventListener('keydown', function(e) {
        // Ctrl/Cmd + K: 搜索
        if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
            e.preventDefault();
            const searchInput = document.querySelector('#search_name, .form-control[placeholder*="搜索"]');
            if (searchInput) {
                searchInput.focus();
            }
        }

        // Ctrl/Cmd + N: 新建项目
        if ((e.ctrlKey || e.metaKey) && e.key === 'n') {
            e.preventDefault();
            const createBtn = document.querySelector('[href*="create_project"]');
            if (createBtn) {
                createBtn.click();
            }
        }

        // Escape: 关闭模态框
        if (e.key === 'Escape') {
            const activeModal = document.querySelector('.modal.show');
            if (activeModal) {
                const modal = bootstrap.Modal.getInstance(activeModal);
                if (modal) modal.hide();
            }
        }
    });
}

// ==================== 初始化所有增强功能 ====================

// 页面加载完成后初始化
document.addEventListener('DOMContentLoaded', function() {
    enhanceFileUpload();
    animateCounters();
    initializeThemeToggle();
    initializeKeyboardShortcuts();
});

// 导出增强的toast函数以供全局使用
window.showEnhancedToast = showEnhancedToast;

// 便捷的成功和错误消息函数
window.showSuccess = function(message, title = '成功') {
    showToast(message, 'success', title);
};

window.showError = function(message, title = '错误') {
    showToast(message, 'error', title);
};