/*
 * This file is part of CHOW-SLAM.
 * Copyright (C) 2026 Wenxuan Ji et al.
 * Created: 2026-07-31.
 *
 * It provides an interoperability workaround for FLANN archive serialization.
 * CHOW-SLAM is distributed under the GNU General Public License v3.0 or later.
 */

#pragma once
#include <unordered_map>
#include <utility>
#include <cstddef>

namespace flann {
namespace serialization {

// 让 FLANN 的 Input/Output Archive 支持 std::unordered_map<K,V>
template <typename Archive, typename K, typename V,
          typename Hash, typename Pred, typename Alloc>
inline void serialize(Archive& ar,
                      std::unordered_map<K,V,Hash,Pred,Alloc>& m)
{
    using size_type = std::size_t;

    if (Archive::is_loading::value) {
        size_type n = 0;         // 非 const
        ar & n;
        m.clear();
        m.reserve(n);
        for (size_type i = 0; i < n; ++i) {
            K k;                 // 非 const
            V v;                 // 非 const
            ar & k;
            ar & v;
            m.emplace(std::move(k), std::move(v));
        }
    } else { // saving
        size_type n = static_cast<size_type>(m.size()); // 非 const
        ar & n;
        for (auto& kv : m) {
            K k = kv.first;      // key 是 const，需要拷贝成非常量
            V v = kv.second;     // value 也拷贝成非常量（不要用 const 引用）
            ar & k;
            ar & v;
        }
    }
}

} // namespace serialization
} // namespace flann
