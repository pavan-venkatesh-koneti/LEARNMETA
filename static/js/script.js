document.addEventListener('DOMContentLoaded', () => {
    // Mobile sidebar drawer toggle
    const sidebar = document.getElementById('dashboardSidebar');
    const backdrop = document.getElementById('sidebarBackdrop');
    const toggleBtn = document.getElementById('sidebarToggle');

    if (sidebar && backdrop && toggleBtn) {
        const closeSidebar = () => {
            sidebar.classList.remove('is-open');
            backdrop.classList.remove('is-open');
            toggleBtn.setAttribute('aria-expanded', 'false');
        };

        toggleBtn.addEventListener('click', () => {
            const isOpen = sidebar.classList.toggle('is-open');
            backdrop.classList.toggle('is-open', isOpen);
            toggleBtn.setAttribute('aria-expanded', String(isOpen));
        });

        backdrop.addEventListener('click', closeSidebar);
        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape') closeSidebar();
        });
    }

    // Auto-scroll AI chat thread to newest message
    const chatThread = document.getElementById('chatThread');
    if (chatThread) {
        chatThread.scrollTop = chatThread.scrollHeight;
    }

    // Loading state on AI / form submissions to prevent duplicate requests
    document.querySelectorAll('form[data-loading-text]').forEach((form) => {
        form.addEventListener('submit', () => {
            const submitButton = form.querySelector('button[type="submit"]');
            if (!submitButton || submitButton.disabled) return;
            const loadingText = form.getAttribute('data-loading-text') || 'Processing...';
            submitButton.disabled = true;
            submitButton.innerHTML = `<span class="lm-spinner" aria-hidden="true"></span><span>${loadingText}</span>`;
        });
    });

    // Submit chat question on Ctrl+Enter or Cmd+Enter
    const chatInput = document.querySelector('.chat-composer textarea');
    if (chatInput) {
        chatInput.addEventListener('keydown', (event) => {
            if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
                event.preventDefault();
                chatInput.form?.requestSubmit();
            }
        });
    }

    // File upload dropzone & filename preview
    const dropzone = document.getElementById('pdfDropzone');
    const fileInput = document.querySelector('#pdfDropzone input[type="file"]');
    const fileLabel = document.getElementById('selectedFileName');
    if (dropzone && fileInput) {
        const updateFileName = () => {
            if (!fileLabel) return;
            const file = fileInput.files && fileInput.files[0];
            fileLabel.textContent = file ? `Selected: ${file.name}` : 'PDF files up to 20 MB';
        };
        fileInput.addEventListener('change', updateFileName);

        ['dragenter', 'dragover'].forEach((evtName) => {
            dropzone.addEventListener(evtName, (e) => {
                e.preventDefault();
                dropzone.classList.add('is-dragover');
            });
        });
        ['dragleave', 'drop'].forEach((evtName) => {
            dropzone.addEventListener(evtName, (e) => {
                e.preventDefault();
                dropzone.classList.remove('is-dragover');
            });
        });
        dropzone.addEventListener('drop', (e) => {
            if (e.dataTransfer?.files?.length) {
                fileInput.files = e.dataTransfer.files;
                updateFileName();
            }
        });
    }

    // Quiz progress tracker
    const quizForm = document.getElementById('takeQuizForm');
    const quizCounter = document.getElementById('quizProgressCounter');
    if (quizForm && quizCounter) {
        const total = Number(quizForm.getAttribute('data-question-count') || 0);
        const updateCounter = () => {
            const answeredNames = new Set();
            quizForm.querySelectorAll('input[type="radio"]:checked').forEach((input) => {
                answeredNames.add(input.name);
            });
            quizCounter.textContent = `${answeredNames.size} of ${total} answered`;
        };
        quizForm.addEventListener('change', updateCounter);
        updateCounter();
    }

    // Password visibility toggles on auth forms
    document.querySelectorAll('input[type="password"]').forEach((input) => {
        const wrapper = document.createElement('div');
        wrapper.className = 'input-wrap';
        input.parentNode.insertBefore(wrapper, input);
        wrapper.appendChild(input);

        const toggle = document.createElement('button');
        toggle.type = 'button';
        toggle.className = 'password-toggle';
        toggle.setAttribute('aria-label', 'Show password');
        toggle.innerHTML = '<i class="bi bi-eye"></i>';
        toggle.addEventListener('click', () => {
            const show = input.type === 'password';
            input.type = show ? 'text' : 'password';
            toggle.setAttribute('aria-label', show ? 'Hide password' : 'Show password');
            toggle.innerHTML = show ? '<i class="bi bi-eye-slash"></i>' : '<i class="bi bi-eye"></i>';
        });
        wrapper.appendChild(toggle);
    });

    // Confirmation dialog for destructive actions
    document.querySelectorAll('form[data-confirm]').forEach((form) => {
        form.addEventListener('submit', (event) => {
            const msg = form.getAttribute('data-confirm');
            if (msg && !window.confirm(msg)) {
                event.preventDefault();
            }
        });
    });
});
