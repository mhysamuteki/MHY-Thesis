// API基础URL
const API_BASE = 'http://localhost:8000';

// 全局状态
let currentUser = null;
let token = localStorage.getItem('token');

// DOM元素
const loginPage = document.getElementById('loginPage');
const registerPage = document.getElementById('registerPage');
const patientDashboard = document.getElementById('patientDashboard');
const doctorDashboard = document.getElementById('doctorDashboard');
const authButtons = document.getElementById('authButtons');
const userMenu = document.getElementById('userMenu');

// 严格的API调用函数 - 完全禁用模拟数据
const api = {
    async request(url, options = {}) {
        // 确保不使用模拟数据
        if (url.includes('/auth/') && options.method === 'POST') {
            console.log(`🔐 严格模式: 调用真实API ${url}`);
        }

        const config = {
            headers: {
                'Content-Type': 'application/json',
                ...options.headers
            },
            ...options
        };

        if (token && !token.includes('mock')) { // 拒绝模拟token
            config.headers.Authorization = `Bearer ${token}`;
        } else if (token && token.includes('mock')) {
            console.warn('🔐 检测到模拟token，拒绝使用');
            token = null;
            localStorage.removeItem('token');
        }

        try {
            console.log(`🔐 发起真实API请求: ${url}`);

            const response = await fetch(`${API_BASE}${url}`, config);
            
            console.log(`🔐 真实API响应: ${url}`, response.status);
            
            if (response.status === 401) {
                this.handleUnauthorized();
                throw new Error('认证失败');
            }

            if (!response.ok) {
                let errorText = '请求失败';
                try {
                    const errorData = await response.json();
                    errorText = errorData.detail || errorData.message || errorText;
                } catch (e) {
                    errorText = await response.text();
                }
                throw new Error(`HTTP ${response.status}: ${errorText}`);
            }

            const data = await response.json();
            console.log(`🔐 真实API数据: ${url}`, data);
            return data;

        } catch (error) {
            console.error(`🔐 真实API请求失败: ${url}`, error);
            throw error;
        }
    },

    handleUnauthorized() {
        console.log('🔐 认证失效，清除状态');
        token = null;
        currentUser = null;
        localStorage.removeItem('token');
        updateUI();
    },

    // 严格的登录API - 完全真实验证
    async login(username, password) {
        console.log('🔐 开始真实登录验证...', { username });
        
        // 验证输入
        if (!username?.trim() || !password?.trim()) {
            throw new Error('用户名和密码不能为空');
        }

        const formData = new URLSearchParams();
        formData.append('username', username);
        formData.append('password', password);
        
        const response = await fetch(`${API_BASE}/auth/login`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/x-www-form-urlencoded',
            },
            body: formData
        });

        console.log('🔐 真实登录响应状态:', response.status);

        // 严格检查响应状态
        if (response.status === 401) {
            throw new Error('用户名或密码错误');
        }
        
        if (response.status === 404) {
            throw new Error('用户不存在');
        }
        
        if (!response.ok) {
            throw new Error(`登录失败: ${response.status} ${response.statusText}`);
        }

        const data = await response.json();
        
        // 严格检查响应数据
        if (!data.access_token) {
            throw new Error('服务器返回数据异常: 缺少token');
        }
        
        if (!data.user || !data.user.id) {
            throw new Error('服务器返回数据异常: 缺少用户信息');
        }

        console.log('🔐 真实登录成功:', data);
        return data;
    },

    async register(userData) {
        return this.request('/auth/register', {
            method: 'POST',
            body: JSON.stringify(userData)
        });
    },

    async getCurrentUser() {
        return this.request('/auth/me');
    },

    // 患者API
    async getPatientDashboard() {
        return this.request('/patient/dashboard');
    },

    async getMyRecords() {
        return this.request('/patient/records');
    },

    // 医生API
    async getDoctorDashboard() {
        return this.request('/doctor/dashboard');
    },

    async getMyPatients() {
        return this.request('/doctor/patients');
    }
};

// 严格的登录函数 - 完全禁用模拟
async function login(username, password) {
    // 清除任何可能的模拟数据
    if (localStorage.getItem('token')?.includes('mock')) {
        localStorage.removeItem('token');
        token = null;
    }
    if (currentUser?.username === '124') { // 清除模拟用户
        currentUser = null;
    }

    // 验证输入
    if (!username?.trim() || !password?.trim()) {
        showError('请输入用户名和密码');
        return false;
    }

    // 显示加载状态
    const submitBtn = document.querySelector('#loginForm button[type="submit"]');
    const originalText = submitBtn.innerHTML;
    submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin mr-2"></i>登录中...';
    submitBtn.disabled = true;

    try {
        console.log('🔐 开始严格登录流程...');
        
        // 调用真实登录API
        const data = await api.login(username, password);
        
        // 保存真实的认证信息
        token = data.access_token;
        localStorage.setItem('token', token);
        currentUser = data.user;
        
        console.log('🔐 真实登录成功，用户:', currentUser);
        
        // 双重验证：确保token真的有效
        console.log('🔐 进行双重验证...');
        const verifiedUser = await api.getCurrentUser();
        
        if (!verifiedUser || !verifiedUser.id) {
            throw new Error('Token验证失败');
        }
        
        currentUser = verifiedUser;
        
        // 更新UI
        updateUI();
        showSuccess(`登录成功！欢迎${currentUser.full_name}`);
        return true;
        
    } catch (error) {
        console.error('🔐 真实登录失败:', error);
        
        // 精确的错误处理
        let errorMessage = '登录失败';
        const errorMsg = error.message.toLowerCase();
        
        if (errorMsg.includes('401') || errorMsg.includes('用户名或密码错误')) {
            errorMessage = '用户名或密码错误';
        } else if (errorMsg.includes('404') || errorMsg.includes('用户不存在')) {
            errorMessage = '用户不存在，请先注册';
        } else if (errorMsg.includes('network') || errorMsg.includes('failed to fetch')) {
            errorMessage = '网络连接失败，请检查后端服务';
        } else {
            errorMessage = error.message;
        }
        
        showError(errorMessage);
        
        // 清除所有状态
        token = null;
        currentUser = null;
        localStorage.removeItem('token');
        updateUI();
        return false;
    } finally {
        submitBtn.innerHTML = originalText;
        submitBtn.disabled = false;
    }
}

// 注册函数
async function register(userData) {
    // 验证输入
    if (!userData.username || !userData.password || !userData.full_name) {
        showError('请填写所有必填字段');
        return;
    }

    if (userData.password.length < 6) {
        showError('密码长度至少6位');
        return;
    }

    // 显示加载状态
    const submitBtn = document.querySelector('#registerForm button[type="submit"]');
    const originalText = submitBtn.innerHTML;
    submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin mr-2"></i>注册中...';
    submitBtn.disabled = true;

    try {
        console.log('🔐 开始真实注册...', userData);
        
        const result = await api.register(userData);
        console.log('🔐 真实注册成功:', result);
        
        showSuccess('注册成功！请登录');
        showLoginPage();
        
        // 清空表单
        document.getElementById('registerForm').reset();
        
    } catch (error) {
        console.error('🔐 真实注册失败:', error);
        
        if (error.message.includes('用户已存在')) {
            showError('用户名或邮箱已存在');
        } else {
            showError('注册失败: ' + error.message);
        }
    } finally {
        submitBtn.innerHTML = originalText;
        submitBtn.disabled = false;
    }
}

function logout() {
    token = null;
    currentUser = null;
    localStorage.removeItem('token');
    updateUI();
    showSuccess('已退出登录');
}

// 严格的用户状态验证
async function verifyTokenAndGetUser() {
    const storedToken = localStorage.getItem('token');
    
    // 拒绝模拟token
    if (!storedToken || storedToken.includes('mock')) {
        console.log('🔐 检测到模拟token或没有token，需要重新登录');
        localStorage.removeItem('token');
        return null;
    }
    
    token = storedToken;
    
    console.log('🔐 严格验证Token...');
    
    try {
        const userData = await api.getCurrentUser();
        console.log('🔐 Token验证成功:', userData);
        
        if (!userData || !userData.id) {
            throw new Error('用户信息不完整');
        }
        
        return userData;
        
    } catch (error) {
        console.error('🔐 Token验证失败:', error);
        token = null;
        localStorage.removeItem('token');
        return null;
    }
}

// 后端健康检查
async function checkBackendHealth() {
    try {
        const response = await fetch(`${API_BASE}/api/health`);
        if (!response.ok) return false;
        const data = await response.json();
        return data.status === 'healthy';
    } catch (error) {
        console.error('🔐 后端健康检查失败:', error);
        return false;
    }
}

// UI更新函数
function updateUI() {
    console.log('🔐 更新UI，当前状态:', { 
        user: currentUser, 
        token: !!token,
        role: currentUser?.role 
    });
    
    // 重置所有页面
    const pages = [loginPage, registerPage, patientDashboard, doctorDashboard];
    pages.forEach(page => page && page.classList.add('hidden'));
    
    // 重置顶部导航
    if (authButtons) authButtons.classList.add('hidden');
    if (userMenu) userMenu.classList.add('hidden');

    // 只有通过真实认证的用户才能看到仪表盘
    if (currentUser && token && !token.includes('mock')) {
        console.log('🔐 显示真实用户界面，角色:', currentUser.role);
        
        // 显示用户菜单
        if (userMenu) {
            userMenu.classList.remove('hidden');
            userMenu.innerHTML = `
                <span class="text-gray-700 font-medium">
                    <i class="fas fa-user mr-1"></i>${currentUser.full_name}
                </span>
                <button onclick="logout()" class="ml-4 text-gray-600 hover:text-gray-900 font-medium">
                    <i class="fas fa-sign-out-alt mr-1"></i>退出
                </button>
            `;
        }

        // 根据真实用户角色显示界面
        if (currentUser.role === 'patient') {
            console.log('🟢 显示患者仪表盘');
            if (patientDashboard) {
                patientDashboard.classList.remove('hidden');
                const welcomeElement = document.getElementById('patientWelcome');
                if (welcomeElement) {
                    welcomeElement.textContent = `欢迎回来，${currentUser.full_name}`;
                }
                loadPatientData();
            }
            
        } else if (currentUser.role === 'doctor') {
            console.log('🔵 显示医生仪表盘');
            if (doctorDashboard) {
                doctorDashboard.classList.remove('hidden');
                const welcomeElement = document.getElementById('doctorWelcome');
                if (welcomeElement) {
                    welcomeElement.textContent = `欢迎回来，${currentUser.full_name}医生`;
                }
                loadDoctorData();
            }
            
        } else {
            console.error('🔴 未知用户角色:', currentUser.role);
            showError('用户角色异常');
            logout();
        }
        
    } else {
        console.log('🔐 显示登录界面（无有效认证）');
        if (authButtons) {
            authButtons.classList.remove('hidden');
            authButtons.innerHTML = `
                <button onclick="showLoginPage()" class="text-gray-600 hover:text-gray-900 font-medium">
                    <i class="fas fa-sign-in-alt mr-1"></i>登录
                </button>
                <button onclick="showRegisterPage()" class="bg-blue-500 text-white px-4 py-2 rounded-lg hover:bg-blue-600 font-medium ml-4">
                    <i class="fas fa-user-plus mr-1"></i>注册
                </button>
            `;
        }
        if (loginPage) loginPage.classList.remove('hidden');
    }
}

function showLoginPage() {
    console.log('🔐 显示登录页面');
    if (loginPage) loginPage.classList.remove('hidden');
    if (registerPage) registerPage.classList.add('hidden');
    if (patientDashboard) patientDashboard.classList.add('hidden');
    if (doctorDashboard) doctorDashboard.classList.add('hidden');
    
    const loginForm = document.getElementById('loginForm');
    if (loginForm) loginForm.reset();
}

function showRegisterPage() {
    console.log('🔐 显示注册页面');
    if (loginPage) loginPage.classList.add('hidden');
    if (registerPage) registerPage.classList.remove('hidden');
    if (patientDashboard) patientDashboard.classList.add('hidden');
    if (doctorDashboard) doctorDashboard.classList.add('hidden');
    
    const registerForm = document.getElementById('registerForm');
    if (registerForm) registerForm.reset();
}

// 患者功能
async function loadPatientData() {
    try {
        console.log('加载真实患者数据...');
        const dashboardData = await api.getPatientDashboard();
        console.log('真实患者仪表盘数据:', dashboardData);
        updatePatientStats(dashboardData);
        
        const records = await api.getMyRecords();
        console.log('真实患者记录数据:', records);
        displayRecords(records);
    } catch (error) {
        console.error('加载患者数据失败:', error);
        showError('加载患者数据失败: ' + error.message);
    }
}

function updatePatientStats(dashboardData) {
    const totalRecordsEl = document.getElementById('totalRecords');
    const pendingReviewsEl = document.getElementById('pendingReviews');
    const currentRiskEl = document.getElementById('currentRisk');
    
    if (totalRecordsEl && dashboardData.stats) {
        totalRecordsEl.textContent = dashboardData.stats.total_records || 0;
    }
    
    if (pendingReviewsEl && dashboardData.stats) {
        pendingReviewsEl.textContent = dashboardData.stats.pending_reviews || 0;
    }
    
    if (currentRiskEl && dashboardData.latest_record) {
        const riskText = dashboardData.latest_record.risk_level === 'low' ? '低风险' : 
                        dashboardData.latest_record.risk_level === 'medium' ? '中风险' : '高风险';
        currentRiskEl.textContent = riskText;
    }
}

function displayRecords(records) {
    const recordsList = document.getElementById('recordsList');
    if (!recordsList) return;
    
    recordsList.innerHTML = '';
    
    if (!records || records.length === 0) {
        recordsList.innerHTML = `
            <div class="text-center py-8 text-gray-500">
                <i class="fas fa-inbox text-4xl mb-3"></i>
                <p>暂无预测记录</p>
                <a href="index.html" class="text-blue-500 hover:underline mt-2 inline-block">立即进行首次预测</a>
            </div>
        `;
        return;
    }
    
    records.forEach(record => {
        const riskClass = `risk-${record.risk_level}`;
        const riskText = record.risk_level === 'low' ? '低风险' : 
                        record.risk_level === 'medium' ? '中风险' : '高风险';
        
        const recordElement = document.createElement('div');
        recordElement.className = `border rounded-lg p-4 ${riskClass} mb-4 card-hover`;
        recordElement.innerHTML = `
            <div class="flex justify-between items-start mb-2">
                <div>
                    <span class="text-sm text-gray-600">${record.date}</span>
                    <span class="ml-3 inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium ${riskClass}">
                        ${riskText}
                    </span>
                </div>
                <div class="text-lg font-semibold">${record.probability}%</div>
            </div>
            <p class="text-gray-700 mb-3">${record.auto_advice}</p>
            ${record.doctor_advice ? `
                <div class="bg-blue-50 border border-blue-200 rounded-lg p-3 mt-2">
                    <h4 class="font-medium text-blue-800 text-sm mb-1">医生建议</h4>
                    <p class="text-blue-700 text-sm">${record.doctor_advice}</p>
                </div>
            ` : record.reviewed ? '' : `
                <div class="bg-yellow-50 border border-yellow-200 rounded-lg p-3 mt-2">
                    <p class="text-yellow-700 text-sm">等待医生审核中...</p>
                </div>
            `}
        `;
        recordsList.appendChild(recordElement);
    });
}

// 医生功能
async function loadDoctorData() {
    try {
        console.log('加载真实医生数据...');
        const dashboardData = await api.getDoctorDashboard();
        console.log('真实医生仪表盘数据:', dashboardData);
        updateDoctorStats(dashboardData);
        
        const patients = await api.getMyPatients();
        console.log('真实患者列表数据:', patients);
        displayPatients(patients);
    } catch (error) {
        console.error('加载医生数据失败:', error);
        showError('加载医生数据失败: ' + error.message);
    }
}

function updateDoctorStats(dashboardData) {
    const totalPatientsEl = document.getElementById('totalPatients');
    const totalPendingEl = document.getElementById('totalPending');
    const highRiskPatientsEl = document.getElementById('highRiskPatients');
    
    if (totalPatientsEl && dashboardData.stats) {
        totalPatientsEl.textContent = dashboardData.stats.total_patients || 0;
    }
    
    if (totalPendingEl && dashboardData.stats) {
        totalPendingEl.textContent = dashboardData.stats.pending_reviews || 0;
    }
    
    if (highRiskPatientsEl && dashboardData.risk_distribution) {
        highRiskPatientsEl.textContent = dashboardData.risk_distribution.high || 0;
    }
}

function displayPatients(patients) {
    const patientsTableBody = document.getElementById('patientsTableBody');
    if (!patientsTableBody) return;
    
    patientsTableBody.innerHTML = '';
    
    if (!patients || patients.length === 0) {
        patientsTableBody.innerHTML = `
            <tr>
                <td colspan="5" class="px-6 py-4 text-center text-gray-500">
                    暂无患者数据
                </td>
            </tr>
        `;
        return;
    }
    
    patients.forEach(patient => {
        const riskClass = `risk-${patient.latest_risk}`;
        const riskText = patient.latest_risk === 'low' ? '低风险' : 
                        patient.latest_risk === 'medium' ? '中风险' : 
                        patient.latest_risk === 'high' ? '高风险' : '未知';
        
        const row = document.createElement('tr');
        row.innerHTML = `
            <td class="px-6 py-4 whitespace-nowrap text-sm font-medium text-gray-900">${patient.name}</td>
            <td class="px-6 py-4 whitespace-nowrap text-sm">
                <span class="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium ${riskClass}">
                    ${riskText}
                </span>
            </td>
            <td class="px-6 py-4 whitespace-nowrap text-sm text-gray-500">${patient.last_update}</td>
            <td class="px-6 py-4 whitespace-nowrap text-sm text-gray-500">${patient.pending_reviews} 条</td>
            <td class="px-6 py-4 whitespace-nowrap text-sm font-medium">
                <button onclick="viewPatientRecords(${patient.id})" class="text-blue-600 hover:text-blue-900 mr-3">查看记录</button>
                <button onclick="reviewPatientRecords(${patient.id})" class="text-green-600 hover:text-green-900">审核</button>
            </td>
        `;
        patientsTableBody.appendChild(row);
    });
}

// 工具函数
function showSuccess(message) {
    const existingAlerts = document.querySelectorAll('.notification-alert');
    existingAlerts.forEach(alert => alert.remove());
    
    const alert = document.createElement('div');
    alert.className = 'notification-alert fixed top-4 right-4 bg-green-500 text-white px-6 py-3 rounded-lg shadow-lg z-50 max-w-sm animate-fade-in';
    alert.innerHTML = `
        <div class="flex items-center justify-between">
            <div class="flex items-center">
                <i class="fas fa-check-circle mr-2"></i>
                <span>${message}</span>
            </div>
            <button onclick="this.parentElement.parentElement.remove()" class="ml-4 text-white hover:text-gray-200">
                <i class="fas fa-times"></i>
            </button>
        </div>
    `;
    document.body.appendChild(alert);
    
    setTimeout(() => {
        if (alert.parentElement) {
            alert.remove();
        }
    }, 3000);
}

function showError(message) {
    const existingAlerts = document.querySelectorAll('.notification-alert');
    existingAlerts.forEach(alert => alert.remove());
    
    const alert = document.createElement('div');
    alert.className = 'notification-alert fixed top-4 right-4 bg-red-500 text-white px-6 py-3 rounded-lg shadow-lg z-50 max-w-sm animate-fade-in';
    alert.innerHTML = `
        <div class="flex items-center justify-between">
            <div class="flex items-center">
                <i class="fas fa-exclamation-triangle mr-2"></i>
                <span>${message}</span>
            </div>
            <button onclick="this.parentElement.parentElement.remove()" class="ml-4 text-white hover:text-gray-200">
                <i class="fas fa-times"></i>
            </button>
        </div>
    `;
    document.body.appendChild(alert);
    
    setTimeout(() => {
        if (alert.parentElement) {
            alert.remove();
        }
    }, 5000);
}

// 初始化应用
async function initializeApp() {
    console.log('🔐 严格初始化应用...');
    
    // 清除模拟数据
    if (localStorage.getItem('token')?.includes('mock')) {
        console.log('🔐 清除模拟token');
        localStorage.removeItem('token');
        token = null;
    }
    
    const isBackendHealthy = await checkBackendHealth();
    if (!isBackendHealthy) {
        showError('后端服务不可用');
    }
    
    if (token && !token.includes('mock')) {
        console.log('🔐 检测到真实Token，验证用户...');
        currentUser = await verifyTokenAndGetUser();
        
        if (currentUser) {
            console.log('🔐 真实用户验证成功');
            updateUI();
        } else {
            console.log('🔐 用户验证失败');
            showLoginPage();
        }
    } else {
        console.log('🔐 没有有效Token，显示登录页面');
        showLoginPage();
    }
}

// 事件监听
document.addEventListener('DOMContentLoaded', function() {
    console.log('🔐 页面加载完成，严格初始化...');
    
    const loginForm = document.getElementById('loginForm');
    const registerForm = document.getElementById('registerForm');
    const showRegister = document.getElementById('showRegister');
    const showLogin = document.getElementById('showLogin');
    
    if (loginForm) {
        loginForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const username = document.getElementById('loginUsername').value;
            const password = document.getElementById('loginPassword').value;
            await login(username, password);
        });
    }
    
    if (registerForm) {
        registerForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            const userData = {
                username: document.getElementById('regUsername').value,
                email: document.getElementById('regEmail').value,
                full_name: document.getElementById('regFullName').value,
                role: document.getElementById('regRole').value,
                password: document.getElementById('regPassword').value
            };
            await register(userData);
        });
    }
    
    if (showRegister) {
        showRegister.addEventListener('click', (e) => {
            e.preventDefault();
            showRegisterPage();
        });
    }
    
    if (showLogin) {
        showLogin.addEventListener('click', (e) => {
            e.preventDefault();
            showLoginPage();
        });
    }

    initializeApp();
});

// 调试工具 - 完全禁用模拟
window.debugAuth = {
    checkStatus: () => {
        console.group('🔐 严格认证状态检查');
        console.log('Token:', token);
        console.log('Token类型:', token?.includes('mock') ? '模拟' : '真实');
        console.log('当前用户:', currentUser);
        console.log('localStorage Token:', localStorage.getItem('token'));
        console.groupEnd();
    },
    
    clearAuth: () => {
        console.log('🔐 清除所有认证状态');
        token = null;
        currentUser = null;
        localStorage.removeItem('token');
        updateUI();
        showSuccess('认证状态已清除');
    },
    
    // 禁用模拟功能
    simulatePatient: () => {
        console.error('❌ 模拟功能已禁用，请使用真实登录');
        showError('模拟功能已禁用，请注册真实用户');
    },
    
    simulateDoctor: () => {
        console.error('❌ 模拟功能已禁用，请使用真实登录');
        showError('模拟功能已禁用，请注册真实用户');
    }
};

// 占位函数
function viewPatientRecords(patientId) {
    showSuccess(`查看患者 ${patientId} 的记录`);
}

function reviewPatientRecords(patientId) {
    showSuccess(`审核患者 ${patientId} 的记录`);
}

// 添加CSS动画样式
const style = document.createElement('style');
style.textContent = `
    .animate-fade-in {
        animation: fadeIn 0.3s ease-in-out;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(-10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .risk-low { 
        background-color: #d1fae5; 
        color: #065f46; 
        border-color: #a7f3d0; 
    }
    
    .risk-medium { 
        background-color: #fef3c7; 
        color: #92400e; 
        border-color: #fcd34d; 
    }
    
    .risk-high { 
        background-color: #fee2e2; 
        color: #991b1b; 
        border-color: #fca5a5; 
    }
    
    .card-hover {
        transition: all 0.3s ease;
    }
    
    .card-hover:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
    }
`;
document.head.appendChild(style);