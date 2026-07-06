import configparser


class Config(object):
    def __init__(self, config_file, dataset_id=None):
        conf = configparser.ConfigParser()
        try:
            conf.read(config_file)
        except Exception as e:
            print(f"loading config: {config_file} failed with error: {e}")

        default_section = "Model_Setup"
        dataset_specific_section = f"{dataset_id}_hyperparams" if dataset_id else None

        def get_param(param_type, name, fallback_value=None, section_override=None):
            primary_section = section_override if section_override else default_section
            
            if dataset_specific_section and conf.has_section(dataset_specific_section) and name in conf.options(dataset_specific_section):
                try:
                    if param_type == 'int':
                        return conf.getint(dataset_specific_section, name)
                    elif param_type == 'float':
                        return conf.getfloat(dataset_specific_section, name)
                    elif param_type == 'boolean':
                        return conf.getboolean(dataset_specific_section, name)
                    elif param_type == 'str':
                        return conf.get(dataset_specific_section, name)
                except (configparser.NoOptionError, ValueError) as e:
                    print(f"Warning: Could not read {name} from {dataset_specific_section}, trying {primary_section}. Error: {e}")

            try:
                if param_type == 'int':
                    return conf.getint(primary_section, name) if fallback_value is None else conf.getint(primary_section, name, fallback=fallback_value)
                elif param_type == 'float':
                    return conf.getfloat(primary_section, name) if fallback_value is None else conf.getfloat(primary_section, name, fallback=fallback_value)
                elif param_type == 'boolean':
                    return conf.getboolean(primary_section, name) if fallback_value is None else conf.getboolean(primary_section, name, fallback=fallback_value)
                elif param_type == 'str':
                    return conf.get(primary_section, name) if fallback_value is None else conf.get(primary_section, name, fallback=fallback_value)
            except (configparser.NoSectionError, configparser.NoOptionError, ValueError) as e:
                print(f"Error reading {name} from {primary_section} (dataset section: {dataset_specific_section}): {e}")
                if fallback_value is not None:
                    print(f"Using provided fallback for {name}: {fallback_value}")
                    return fallback_value
                else:
                    raise ValueError(f"Mandatory parameter {name} not found in {primary_section} or {dataset_specific_section} and no fallback provided.") from e

        # Parameter
        self.fdim = get_param("int", "fdim", section_override="Data_Setting")
        self.k = get_param("int", "k")
        self.radius = get_param("int", "radius")
        self.seed = get_param("int", "seed")
        self.lr = get_param("float", "lr")
        self.weight_decay = get_param("float", "weight_decay")
        self.nhid1 = get_param("int", "nhid1")
        self.nhid2 = get_param("int", "nhid2")

        self.dropout = get_param("float", "dropout")
        self.epochs = get_param("int", "epochs")
        self.alpha = get_param("float", "alpha")
        self.cluster_center_loss_weight = get_param("float", "cluster_center_loss_weight", fallback_value=0.1)
        self.smoothness_weight = get_param("float", "smoothness_weight", fallback_value=0.1)
        
        self.no_cuda = get_param("boolean", "no_cuda")
        self.no_seed = get_param("boolean", "no_seed")
        
        self.kmeans_n_init = get_param("str", "kmeans_n_init")
        self.dcir_loss_weight = get_param("float", "dcir_loss_weight", fallback_value=0.01)

        self.log_interval = get_param("int", "log_interval", fallback_value=10)

        self.cluster_center_loss_weight = get_param("float", "cluster_center_loss_weight", fallback_value=getattr(self, 'cluster_center_loss_weight', 0.1))
        self.smoothness_weight = get_param("float", "smoothness_weight", fallback_value=getattr(self, 'smoothness_weight', 0.1))
        self.dcir_loss_weight = get_param("float", "dcir_loss_weight", fallback_value=getattr(self, 'dcir_loss_weight', 0.01))