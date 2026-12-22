#include "event_bus.h"

#include <algorithm>

namespace bmoe::server {

std::shared_ptr<EventBus::Queue> EventBus::subscribe(bool local) {
    std::lock_guard<std::mutex> lk(m_);
    if (subs_.size() >= max_subs_) return nullptr;
    auto q = std::make_shared<Queue>();
    q->local = local;
    subs_.push_back(q);
    return q;
}

std::shared_ptr<EventBus::Queue> EventBus::subscribe_with_initial(
    bool local, const std::function<std::vector<std::pair<std::string, json>>()>& initial) {
    std::lock_guard<std::mutex> publication(publish_m_);
    auto q = subscribe(local);
    if (!q) return nullptr;
    const auto events = initial();
    {
        std::lock_guard<std::mutex> lk(q->m);
        for (const auto& item : events) q->frames.push_back(frame(item.first, item.second));
    }
    return q;
}

void EventBus::unsubscribe(const std::shared_ptr<Queue> & q) {
    std::lock_guard<std::mutex> lk(m_);
    subs_.erase(std::remove(subs_.begin(), subs_.end(), q), subs_.end());
}

std::string EventBus::frame(const std::string & event, const json & data) {
    return "event: " + event + "\ndata: " + data.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
}

void EventBus::set_listener(Listener l) {
    std::lock_guard<std::mutex> lk(listener_m_);
    listener_ = std::move(l);
}

void EventBus::publish(const std::string & event, const json & data, Audience audience) {
    std::lock_guard<std::mutex> publication(publish_m_);
    publish_locked(event, data, audience);
}

void EventBus::publish_lazy(const std::string & event, const std::function<json()>& data, Audience audience) {
    std::lock_guard<std::mutex> publication(publish_m_);
    publish_locked(event, data(), audience);
}

void EventBus::publish_locked(const std::string & event, const json & data, Audience audience) {
    {
        std::lock_guard<std::mutex> lk(listener_m_);
        if (listener_) listener_(event, data);
    }
    const std::string f = frame(event, data);
    std::vector<std::shared_ptr<Queue>> subs;
    {
        std::lock_guard<std::mutex> lk(m_);
        subs = subs_;
    }
    for (const auto & q : subs) {
        if (audience == Audience::LocalOnly && !q->local) continue;
        {
            std::lock_guard<std::mutex> lk(q->m);
            if (q->closed) continue;
            if (q->frames.size() >= k_max_backlog) q->frames.pop_front();
            q->frames.push_back(f);
        }
        q->cv.notify_one();
    }
}

void EventBus::close_all() {
    std::vector<std::shared_ptr<Queue>> subs;
    {
        std::lock_guard<std::mutex> lk(m_);
        subs = subs_;
    }
    for (const auto & q : subs) {
        {
            std::lock_guard<std::mutex> lk(q->m);
            q->closed = true;
        }
        q->cv.notify_all();
    }
}

bool EventBus::next(Queue & q, std::string & out, std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lk(q.m);
    q.cv.wait_for(lk, timeout, [&] { return q.closed || !q.frames.empty(); });
    if (q.closed) return false;
    out.clear();
    if (!q.frames.empty()) {
        out = std::move(q.frames.front());
        q.frames.pop_front();
    }
    return true;
}

} // namespace bmoe::server
