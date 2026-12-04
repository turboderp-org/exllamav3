py::class_<BC_AttnResidual, std::shared_ptr<BC_AttnResidual>>(m, "BC_AttnResidual").def
(
    py::init<
        int,
        std::vector<int>,
        std::vector<int>,
        c10::optional<at::Tensor>,
        c10::optional<at::Tensor>,
        c10::optional<at::Tensor>,
        c10::optional<at::Tensor>,
        c10::optional<at::Tensor>,
        c10::optional<at::Tensor>,
        float,
        float,
        float,
        c10::optional<at::Tensor>,
        int,
        int
    >(),
    py::arg("dim"),
    py::arg("src_slots"),
    py::arg("prev_slots"),
    py::arg("queries"),
    py::arg("norm_w"),
    py::arg("msg_queries"),
    py::arg("gate_down"),
    py::arg("gate_forget"),
    py::arg("gate_gain"),
    py::arg("mix_eps"),
    py::arg("norm_eps"),
    py::arg("gate_eps"),
    py::arg("conv_weight"),
    py::arg("conv_offset"),
    py::arg("push_slot")
)
.def("scratch_size", &BC_AttnResidual::scratch_size)
.def("mix", &BC_AttnResidual::mix,
    py::arg("x"),
    py::arg("out"),
    py::arg("later"),
    py::arg("scratch") = c10::nullopt
)
.def("apply", &BC_AttnResidual::apply,
    py::arg("y"),
    py::arg("x"),
    py::arg("conv_state"),
    py::arg("slots"),
    py::arg("mode"),
    py::arg("scratch") = c10::nullopt
);
